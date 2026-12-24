import {useEffect,useState,useRef} from 'react'
import {createRoot} from 'react-dom/client'
import Markdown from 'react-markdown'
import gfm from 'remark-gfm'
import math from 'remark-math'
import katex from 'rehype-katex'
import 'katex/dist/katex.min.css'
import {BookOpen, ArrowUp, Plus, Folder, Search, Download, MessageSquare, Layers, FileText, X, Library} from 'lucide-react'
import './style.css'

type Paper={id:string,title:string,topic:string,status:string,source:string}
type Detail=Paper & {report:Record<string,string>,md:string,tables_json:{caption:string,markdown:string,data:unknown}[]}
type Turn={q:string,answer:string,mode:string}
type Data={papers:Paper[],threads:{id:string,title:string,ids:string[]}[],provider?:string|null,online:boolean,dense:boolean,runtime:{state:string,detail:string}}
async function api(path:string,body?:FormData){
  const res=await fetch('/api/'+path,body?{method:'POST',body,headers:{'X-PaperLens':'1'}}:{})
  if(!res.ok)throw Error(await res.text())
  return res.json()
}
const MD=({text}:{text:string})=><div className="markdown"><Markdown remarkPlugins={[gfm,math]} rehypePlugins={[katex]} skipHtml components={{img:()=>null,a:({children})=><span>{children}</span>}}>{text}</Markdown></div>
function Exports({path}:{path:string}){
  return <div className="exports"><Download size={15}/>{['md','docx','pdf'].map(f=><a key={f} href={'/api/export/'+path+'/'+f} download>{f.toUpperCase()}</a>)}</div>
}
function App(){
  const [data,set]=useState<Data>({papers:[],threads:[],online:false,dense:false,runtime:{state:'Ready',detail:'Ready'}})
  const [paper,show]=useState<Detail>()
  const [tab,view]=useState('Analysis')
  const [error,fail]=useState('')
  const [filter,search]=useState('')
  const [ids,scope]=useState<string[]>([])
  const [chat,toggle]=useState(false)
  const [tid,thread]=useState('')
  const [turns,history]=useState<Turn[]>([])
  const [q,ask]=useState('')
  const [mode,route]=useState('Auto')
  const [busy,wait]=useState(false)
  const [liveProgress,setProgress]=useState('')
  const input=useRef<HTMLInputElement>(null)
  const ready=data.papers.filter(p=>p.status==='Ready')
  const filtered=data.papers.filter(p=>(p.title+' '+p.topic).toLowerCase().includes(filter.toLowerCase()))
  const topics=[...new Set(filtered.map(p=>p.topic))]
  const selected=ids.length?ids:ready.map(p=>p.id)
  const refresh=()=>api('library').then(set).catch(e=>fail(String(e)))
  useEffect(()=>{refresh();const t=setInterval(refresh,4500);return()=>clearInterval(t)},[])
  useEffect(()=>{
    if(!paper&&ready.length&&!chat){
      const key=new URLSearchParams(location.search).get('paper')
      openPaper(ready.find(p=>p.id===key)||ready[0])
    }
  },[data])
  async function openPaper(p:Paper){
    try{show(await api('papers/'+p.id));view('Analysis');toggle(false)}
    catch(e){fail(String(e))}
  }
  async function reanalyze(id:string){
    wait(true);setProgress('Queuing re-analysis');fail('')
    try{await api('papers/'+id+'/reanalyze',new FormData());show(undefined)}
    catch(e){fail(String(e))}finally{await refresh();wait(false);setProgress('')}
  }
  function start(values:string[]){
    scope(values);history([]);thread('');toggle(true);ask('')
  }
  async function resume(id:string){
    try{const t=await api('threads/'+id);history(t.messages);scope(t.ids);thread(id);toggle(true);ask('')}
    catch(e){fail(String(e))}
  }
  async function upload(files?:File[]){
    wait(true);setProgress('Uploading papers');fail('')
    try{
      if(!files)await api('examples',new FormData())
      else{
        const dupes:string[]=[]
        for(const file of files){
          const body=new FormData();body.append('file',file)
          const res=await api('upload',body)
          if(res.duplicate)dupes.push(file.name)
        }
        if(dupes.length)fail('Already in library: '+dupes.join(', ')+'. Open it and use Re-analyze to process it again.')
      }
    }catch(e){fail(String(e))}finally{await refresh();wait(false);setProgress('')}
  }
  async function send(){
    if(!q.trim()||busy||!selected.length)return
    wait(true);setProgress('Preparing question');fail('')
    const turn={q,answer:'',mode}
    history([...turns,turn])
    try{
      const res=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json','X-PaperLens':'1'},body:JSON.stringify({ids:selected,q,tid,mode})})
      if(!res.ok)throw Error(await res.text())
      const reader=res.body!.pipeThrough(new TextDecoderStream()).getReader()
      let buffer=''
      while(true){
        const {value,done}=await reader.read()
        if(done)break
        buffer+=value
        const events=buffer.split('\n\n');buffer=events.pop()!
        for(const line of events){
          const event=JSON.parse(line.slice(6))
          if(event.error)throw Error(event.error)
          if(event.mode)turn.mode=event.mode
          if(event.progress)setProgress(event.progress)
          if(event.token)turn.answer+=event.token
          if(event.tid){await resume(event.tid);await refresh();setProgress('');return}
          history([...turns,{...turn}])
        }
      }
      throw Error('Stream interrupted')
    }catch(e){fail(String(e));history(turns)}finally{wait(false);setProgress('')}
  }
  const progress=liveProgress||data.runtime?.detail||'Ready'
  return <div className="shell">
    <aside>
      <div className="brand"><Layers/> PaperLens</div>
      <input type="file" accept=".pdf" multiple hidden ref={input} onChange={e=>{upload(Array.from(e.target.files||[]));e.target.value=''}}/>
      <button className="primary" disabled={busy} onClick={()=>input.current?.click()}><Plus/>Import PDFs</button>
      <label className="search"><Search size={17}/><input placeholder="Find a paper" value={filter} onChange={e=>search(e.target.value)}/></label>
      <div className="label">Library <span>{data.papers.length}</span></div>
      {topics.map(topic=><div key={topic}><h4><Folder size={16}/>{topic}</h4>
        {filtered.filter(p=>p.topic===topic).map(p=><div key={p.id} className={'row '+(!chat&&paper?.id===p.id?'active':'')}>
          {p.status==='Ready'&&<input aria-label={'Include '+p.title} type="checkbox" disabled={busy} checked={ids.includes(p.id)} onChange={()=>start(ids.includes(p.id)?ids.filter(i=>i!==p.id):[...ids,p.id])}/>}
          <button disabled={busy||p.status!=='Ready'} onClick={()=>openPaper(p)}>{p.title}{p.status!=='Ready'&&<small>{p.status}</small>}</button>
        </div>)}</div>)}
      {!filtered.length&&<small>{filter?'No matches':'No papers yet'}</small>}
      <button className="new" disabled={busy||!ready.length} onClick={()=>start(ids)}><MessageSquare size={16}/>New chat · {ids.length||'All'} papers</button>
      {!!data.threads.length&&<div className="label">Conversations</div>}
      {data.threads.map(t=><button className={'past '+(chat&&tid===t.id?'active':'')} disabled={busy} key={t.id} onClick={()=>resume(t.id)}>{t.title}</button>)}
    </aside>
    <main>
      <header><span><Library size={16}/>{chat?'Conversation':'Reading room'}</span><small>{data.online?data.provider || 'AI enabled':'Offline excerpts'} · {data.dense?'Hybrid':'Keyword'} search</small></header>
      <div className={'agent-progress '+(progress!=='Ready'?'active':'')}><i/><span>{progress}</span></div>
      {error&&<div role="alert">{error}<button onClick={()=>fail('')}><X/></button></div>}
      <article>
      {chat?<><div className="label">Research chat</div><h1>{tid?turns[0]?.q:'Ask across papers'}</h1>
        <div className="chips"><button disabled={busy} onClick={()=>start([])}>All papers</button>
        {selected.map((i,n)=><button key={i} disabled={busy||selected.length===1} onClick={()=>start(selected.filter(x=>x!==i))}>P{n+1} · {ready.find(p=>p.id===i)?.title}<X size={13}/></button>)}</div>
        <small>Changing the selection starts a new conversation.</small>
        {tid&&<Exports path={'thread/'+tid}/>}
        {turns.map((t,i)=><section key={i}><small>{t.mode}</small>{(!tid||i>0)&&<h2>{t.q}</h2>}<MD text={t.answer||'Reading papers…'}/></section>)}
        <form onSubmit={e=>{e.preventDefault();send()}}>
          <textarea aria-label="Question" value={q} onChange={e=>ask(e.target.value)} placeholder="Compare the evaluation methods and results…" disabled={busy}/>
          <div><select value={mode} onChange={e=>route(e.target.value)}>{['Auto','Summary','Full','Evidence'].map(x=><option key={x}>{x}</option>)}</select>
          <button className="primary" disabled={busy||!q.trim()}>{busy?'Working…':'Ask'}<ArrowUp size={16}/></button></div>
        </form>
        {!data.online&&<small>Offline mode displays source text. Configure Codex CLI, OpenRouter, or a local model for generated answers.</small>}
      </>:paper?<><div className="label">{paper.topic} / {paper.source}</div><h1>{paper.title}</h1>
        <div className="actions"><button className="primary" disabled={busy} onClick={()=>start([paper.id])}><MessageSquare size={16}/>Ask this paper</button>{!paper.id.startsWith('example-')&&<button className="new" disabled={busy} onClick={()=>reanalyze(paper.id)}>Re-analyze</button>}<Exports path={'paper/'+paper.id}/></div>
        <nav>{['Analysis','Tables','Source'].map(x=><button className={tab===x?'on':''} key={x} onClick={()=>view(x)}>{x}{x==='Tables'?' · '+paper.tables_json.length:''}</button>)}</nav>
        {tab==='Analysis'?Object.entries(paper.report).slice(2).map(([k,v],i)=><section key={k}><h2><b>0{i+1}</b>{k.replaceAll('_',' ')}</h2><MD text={v}/></section>):
        tab==='Source'?<MD text={paper.md}/>:paper.tables_json.length?paper.tables_json.map((t,i)=><section key={i}><h2>{t.caption||'Table '+(i+1)}</h2><MD text={t.markdown}/><details><summary>Structured JSON</summary><pre>{JSON.stringify(t.data,null,2)}</pre></details></section>):<p>No tables detected in this paper.</p>}
      </>:<div className="empty"><BookOpen size={44}/><h1>Your research library</h1><p>Import a PDF to inspect its sections, explore tables and compare findings across papers.</p>
      <button disabled={busy} className="primary" onClick={()=>input.current?.click()}><FileText size={17}/>Choose PDFs</button>
      <button className="new" disabled={busy} onClick={()=>upload()}>Load three fictional studies</button></div>}
      </article>
    </main>
  </div>
}
createRoot(document.getElementById('root')!).render(<App/>)
