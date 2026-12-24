"""Download a Hugging Face model into C:\\Projects\\models and optionally wire it into .env.

Examples:
  # Ungated full bf16 Gemma 3 4B IT (8.05 GB; runs bf16 on GPU and auto 4-bit NF4 on CPU):
  .venv\\Scripts\\python.exe download_model.py unsloth/gemma-3-4b-it --set-env

  # Ungated pre-quantized 4-bit Gemma 3 4B IT (3.04 GB; smaller download for CPU / low-VRAM GPU):
  .venv\\Scripts\\python.exe download_model.py unsloth/gemma-3-4b-it-bnb-4bit --set-env

  # Official gated Google repo (requires accepting the Gemma license on huggingface.co + HF_TOKEN):
  .venv\\Scripts\\python.exe download_model.py google/gemma-3-4b-it --token hf_xxx --set-env
"""
import argparse
import os
import re
import sys
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
DEFAULT_MODELS_DIR = Path(r"C:\Projects\models")


def update_env(env_path: Path, model_dir: Path, use_local_first: bool):
    text = env_path.read_text(encoding="utf-8") if env_path.exists() else ""
    line = f"LOCAL_MODEL_PATH={model_dir}"
    if re.search(r"(?m)^LOCAL_MODEL_PATH=.*$", text):
        text = re.sub(r"(?m)^LOCAL_MODEL_PATH=.*$", lambda _: line, text)
    else:
        text = text.rstrip() + "\n" + line + "\n"
    if use_local_first:
        if re.search(r"(?m)^LLM_PROVIDERS=.*$", text):
            text = re.sub(r"(?m)^LLM_PROVIDERS=.*$", "LLM_PROVIDERS=local,openrouter,codex", text)
        else:
            text = "LLM_PROVIDERS=local,openrouter,codex\n" + text
    env_path.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Download a local Hugging Face model for PaperLens.")
    parser.add_argument("repo", nargs="?", default="google/gemma-3-4b-it",
                        help="Hugging Face repo ID (default: google/gemma-3-4b-it)")
    parser.add_argument("--dir", type=Path, default=DEFAULT_MODELS_DIR,
                        help="Parent folder for downloaded models (default: C:\\Projects\\models)")
    parser.add_argument("--token", default=os.getenv("HF_TOKEN") or None,
                        help="Hugging Face access token (required for gated repos like google/gemma-3-4b-it)")
    parser.add_argument("--set-env", action="store_true",
                        help="Update LOCAL_MODEL_PATH in .env after downloading")
    parser.add_argument("--local-first", action="store_true",
                        help="Also set LLM_PROVIDERS=local,openrouter,codex in .env")
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    folder_name = args.repo.strip().replace("/", "--")
    target = args.dir / folder_name
    target.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {args.repo} -> {target} ...")
    try:
        snapshot_download(
            repo_id=args.repo,
            local_dir=str(target),
            token=args.token,
            ignore_patterns=["*.pth", "original/*"],
        )
    except GatedRepoError:
        sys.exit(
            f"\nAccess denied: '{args.repo}' is a gated Hugging Face repository.\n"
            f"Option 1 (official Google repo):\n"
            f"  1. Accept the Gemma license at https://huggingface.co/{args.repo}\n"
            f"  2. Create a Read token at https://huggingface.co/settings/tokens\n"
            f"  3. Re-run with: .venv\\Scripts\\python.exe download_model.py {args.repo} --token hf_... --set-env\n\n"
            f"Option 2 (no token needed — identical ungated Gemma 3 4B IT mirrors):\n"
            f"  Full bf16 (8.05 GB, GPU bf16 + CPU 4-bit): .venv\\Scripts\\python.exe download_model.py unsloth/gemma-3-4b-it --set-env\n"
            f"  Pre-quantized 4-bit (3.04 GB, faster load): .venv\\Scripts\\python.exe download_model.py unsloth/gemma-3-4b-it-bnb-4bit --set-env"
        )
    except HfHubHTTPError as err:
        sys.exit(f"Hugging Face download error: {err}")

    print(f"Download complete: {target}")
    if args.set_env:
        env_path = ROOT / ".env"
        update_env(env_path, target, args.local_first)
        print(f"Updated {env_path} -> LOCAL_MODEL_PATH={target}")
        if args.local_first:
            print("Set LLM_PROVIDERS=local,openrouter,codex")
    else:
        print(f"To use in PaperLens, set in .env:\n  LOCAL_MODEL_PATH={target}")


if __name__ == "__main__":
    main()
