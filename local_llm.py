"""Local Hugging Face chat model with automatic GPU / 4-bit CPU adaptation.

- GPU available (CUDA / MPS / XPU): runs in native half-precision (bf16/fp16) when the model
  fits in VRAM, or automatically switches to 4-bit NF4 on CUDA if weights exceed 75% of VRAM.
- CPU-only machine: automatically loads in 4-bit NF4 via bitsandbytes when installed (cutting
  RAM usage by ~4x so 3B-7B models fit on 16 GB laptops), falling back to fp32 if unavailable.

Heavy imports (torch/transformers) happen only when the model is first used. The model is
unloaded after LOCAL_IDLE_SECONDS without use.
"""
import gc
import importlib.util
import json
import logging
import os
import sys
import threading
from pathlib import Path

# The SSE iterator may be resumed on a different worker thread.
lock = threading.Lock()
state = {}
timer = None


def model_path():
    path = os.getenv("LOCAL_MODEL_PATH", "").strip().strip('"')
    if path and (Path(path) / "config.json").exists():
        return Path(path)
    return None


def has_bitsandbytes():
    return importlib.util.find_spec("bitsandbytes") is not None


def is_prequantized(path):
    try:
        cfg = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
        return bool(cfg.get("quantization_config"))
    except Exception:
        return False


def weight_bytes(path):
    files = list(Path(path).glob("*.safetensors")) or list(Path(path).glob("*.bin"))
    return sum(f.stat().st_size for f in files)


def resolve_device(torch_mod):
    configured = (os.getenv("LOCAL_DEVICE") or "auto").strip().lower()
    if configured != "auto":
        return configured
    if torch_mod.cuda.is_available():
        return "cuda"
    if hasattr(torch_mod, "xpu") and torch_mod.xpu.is_available():
        return "xpu"
    if hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_quantization(device, path, torch_mod=None):
    """Choose '4bit', '8bit', 'prequantized', or 'none' based on config and hardware."""
    if is_prequantized(path):
        return "prequantized", False
    choice = (os.getenv("LOCAL_QUANTIZATION") or "auto").strip().lower()
    if choice in ("none", "fp16", "bf16", "fp32", "off", "0", "false"):
        return "none", True
    if choice in ("4bit", "8bit"):
        if device not in ("cuda", "cpu"):
            raise ValueError(f"{choice} quantization requires CUDA or CPU, got device={device!r}")
        if not has_bitsandbytes():
            raise RuntimeError(f"LOCAL_QUANTIZATION={choice} requires bitsandbytes (pip install bitsandbytes)")
        return choice, True
    if choice != "auto":
        raise ValueError(f"Unknown LOCAL_QUANTIZATION={choice!r}. Use auto, 4bit, 8bit, or none.")

    # Automatic hardware-aware selection:
    bnb = has_bitsandbytes()
    if device == "cpu":
        if not bnb:
            logging.warning("bitsandbytes not installed; loading CPU model unquantized")
        return ("4bit" if bnb else "none"), False
    if device == "cuda" and bnb and torch_mod is not None:
        try:
            vram = torch_mod.cuda.get_device_properties(0).total_memory
            size = weight_bytes(path)
            if size and size > vram * 0.75:
                return "4bit", False
        except Exception:
            pass
    return "none", False


def max_chars():
    raw = (os.getenv("LOCAL_MAX_CHARS") or "auto").strip().lower()
    if raw != "auto":
        return int(raw)
    device = state.get("device")
    if device is None:
        configured = (os.getenv("LOCAL_DEVICE") or "auto").strip().lower()
        if configured in ("cuda", "mps", "xpu"):
            device = configured
        elif "torch" in sys.modules:
            device = resolve_device(sys.modules["torch"])
        else:
            device = "cpu"
    return 120000 if device != "cpu" else 24000


def label():
    path = model_path()
    if not path:
        return "Local model"
    profile = state.get("profile")
    return f"Local model ({path.name} · {profile})" if profile else f"Local model ({path.name})"


def _release():
    with lock:
        if threading.current_thread() is timer:
            was_cuda = state.get("device") == "cuda"
            state.clear()
            gc.collect()
            if was_cuda and "torch" in sys.modules:
                sys.modules["torch"].cuda.empty_cache()
            logging.info("Local model released after idle timeout")


def _touch():
    global timer
    if timer:
        timer.cancel()
    timer = threading.Timer(int(os.getenv("LOCAL_IDLE_SECONDS", "300")), _release)
    timer.daemon = True
    timer.start()


def _configure_threads(torch_mod, device):
    if device != "cpu":
        return
    threads = int(os.getenv("LOCAL_THREADS") or "0")
    if threads > 0:
        torch_mod.set_num_threads(threads)


def model_type(path):
    try:
        cfg = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
        return str(cfg.get("model_type") or "").lower()
    except Exception:
        return ""


def _native_dtype(torch_mod, device, path=None):
    no_fp16 = model_type(path).startswith(("gemma2", "gemma3")) if path else False
    if device == "cuda":
        if torch_mod.cuda.is_bf16_supported():
            return torch_mod.bfloat16
        return torch_mod.float32 if no_fp16 else torch_mod.float16
    if device in ("mps", "xpu"):
        return torch_mod.float32 if no_fp16 else torch_mod.float16
    return torch_mod.float32


def _dtype_tag(torch_mod, dtype):
    return {torch_mod.bfloat16: "bf16", torch_mod.float16: "fp16", torch_mod.float32: "fp32"}.get(dtype, str(dtype))


def _load_model(path, device, quant, torch_mod):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    device_map = {"": 0} if device == "cuda" else device
    if quant == "4bit":
        compute_dtype = _native_dtype(torch_mod, device, path)
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
            llm_int8_skip_modules=["vision_tower", "multi_modal_projector"],
        )
        model = AutoModelForCausalLM.from_pretrained(
            path, quantization_config=qcfg, device_map=device_map, low_cpu_mem_usage=True
        )
        return model, f"{device.upper()} 4-bit"
    if quant == "8bit":
        qcfg = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_skip_modules=["vision_tower", "multi_modal_projector"],
        )
        model = AutoModelForCausalLM.from_pretrained(
            path, quantization_config=qcfg, device_map=device_map, low_cpu_mem_usage=True
        )
        return model, f"{device.upper()} 8-bit"
    if quant == "prequantized":
        model = AutoModelForCausalLM.from_pretrained(path, device_map=device_map, low_cpu_mem_usage=True)
        return model, f"{device.upper()} quantized"
    dtype = _native_dtype(torch_mod, device, path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, low_cpu_mem_usage=True).to(device)
    return model, f"{device.upper()} {_dtype_tag(torch_mod, dtype)}"


def _load():
    if "model" in state:
        return state["tokenizer"], state["model"]
    import torch
    from transformers import AutoTokenizer
    path = model_path()
    if not path:
        raise FileNotFoundError("LOCAL_MODEL_PATH does not point to a model folder with config.json")
    device = resolve_device(torch)
    _configure_threads(torch, device)
    quant, explicit = resolve_quantization(device, path, torch)
    logging.info("Loading local model %s on %s (quantization=%s)", path, device, quant)
    tokenizer = AutoTokenizer.from_pretrained(path)
    try:
        model, profile = _load_model(path, device, quant, torch)
    except Exception as error:
        if explicit or quant == "none":
            raise
        logging.warning("Automatic %s load failed (%s); retrying unquantized", quant, error)
        model, profile = _load_model(path, device, "none", torch)
    model.eval()
    state.update(tokenizer=tokenizer, model=model, device=device, profile=profile)
    return tokenizer, model


def fit(content, limit):
    """Keep the start and end of oversized input (question/conclusion live at the end)."""
    if len(content) <= limit:
        return content
    head = int(limit * 0.75)
    tail = limit - head
    return (content[:head] + "\n\n[... middle omitted to fit the local model context ...]\n\n"
            + content[-tail:])


def generate(system, content, json_mode=False):
    """Stream text from the local model."""
    from transformers import TextIteratorStreamer
    if json_mode:
        system += "\nRespond with a single JSON object only. No code fences, no commentary."
    with lock:
        _touch()
        tokenizer, model = _load()
        content = fit(content, max_chars())
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        target = getattr(model, "device", None) or state.get("device", "cpu")
        inputs = tokenizer(prompt, return_tensors="pt").to(target)
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True,
                                        timeout=int(os.getenv("LOCAL_TIMEOUT", "900")))
        errors = []

        def run():
            try:
                model.generate(**inputs, streamer=streamer, do_sample=False, repetition_penalty=1.05,
                               max_new_tokens=int(os.getenv("LOCAL_MAX_TOKENS", "2048")),
                               pad_token_id=tokenizer.eos_token_id)
            except Exception as error:  # surface errors from the worker thread
                errors.append(error)
                streamer.end()

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        try:
            for text in streamer:
                if text:
                    yield text
        finally:
            worker.join()
            _touch()
        if errors:
            raise RuntimeError(f"Local model failed: {errors[0]}") from errors[0]
