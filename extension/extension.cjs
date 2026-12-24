const vscode = require('vscode')
const origin = 'http://127.0.0.1:8765'
let output
let statusBar
let statusTimer
let lastRuntime = ''

function log(message) {
  output?.appendLine(`[${new Date().toLocaleTimeString()}] ${message}`)
}

function activate(context) {
  output = vscode.window.createOutputChannel('PaperLens')
  statusBar = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Left, 100)
  statusBar.text = '$(sync~spin) PaperLens: starting'
  statusBar.show()
  context.subscriptions.push(output, statusBar)
  log('Extension activated')
  const pollRuntime = async () => {
    try {
      const response = await fetch(origin + '/api/runtime')
      if (!response.ok) throw Error(`API returned ${response.status}`)
      const current = await response.json()
      const label = current.detail || current.state || 'Ready'
      statusBar.text = current.state === 'Ready' ? '$(check) PaperLens: Ready' : `$(sync~spin) PaperLens: ${label}`
      if (label !== lastRuntime) { log(`Agent state: ${label}`); lastRuntime = label }
    } catch (error) {
      statusBar.text = '$(circle-slash) PaperLens: API offline'
      if (lastRuntime !== 'API offline') { log(`API unavailable: ${error.message}`); lastRuntime = 'API offline' }
    }
  }
  statusTimer = setInterval(pollRuntime, 1000)
  pollRuntime()
  const change = new vscode.EventEmitter()
  const tree = {
    onDidChangeTreeData: change.event,
    getTreeItem: item => item,
    async getChildren(parent) {
      if (parent) return parent.children || []
      try {
        const response = await fetch(origin + '/api/library')
        if (!response.ok) throw Error('Offline')
        const {papers} = await response.json()
        const topics = new Map()
        for (const p of papers) {
          if (!topics.has(p.topic)) topics.set(p.topic, [])
          const item = new vscode.TreeItem(p.title)
          item.description = p.status === 'Ready' ? p.source : p.status
          if (p.status === 'Ready') item.command = {command:'paperlens.open',title:'Read',arguments:[p.id]}
          topics.get(p.topic).push(item)
        }
        return [...topics].map(([topic,children])=>Object.assign(
          new vscode.TreeItem(topic,vscode.TreeItemCollapsibleState.Expanded),{children}))
      } catch {
        log('Library refresh failed: PaperLens API is offline')
        return [new vscode.TreeItem('Start PaperLens on port 8765 and refresh')]
      }
    }
  }
  function command(name, run) {
    context.subscriptions.push(vscode.commands.registerCommand('paperlens.' + name,
      async (...args) => {
        try {await run(...args)}
        catch(e){vscode.window.showErrorMessage('PaperLens: '+e.message)}
      }))
  }
  context.subscriptions.push(change,vscode.window.registerTreeDataProvider('paperlens.library',tree))
  command('refresh',()=>change.fire())
  command('showLogs',()=>output.show())
  command('open',async id=>{
    const url = origin+'/?paper='+encodeURIComponent(typeof id==='string'?id:'')
    const panel = vscode.window.createWebviewPanel('paperlens.reader','PaperLens',vscode.ViewColumn.Active,
      {enableScripts:true,retainContextWhenHidden:true,localResourceRoots:[]})
    panel.webview.html = '<!doctype html><html><head><meta http-equiv="Content-Security-Policy" content="default-src none; frame-src '+origin+'; style-src \'unsafe-inline\'"></head><body style="margin:0;padding:0"><iframe title="PaperLens" style="border:0;width:100vw;height:100vh" src="'+url+'"></iframe></body></html>'
  })
  command('import',async ()=>{
    log('Import started')
    const files = await vscode.window.showOpenDialog({canSelectMany:true,filters:{Papers:['pdf']}})
    for(const file of files || []){
      const data = new FormData()
      data.append('file',new Blob([await vscode.workspace.fs.readFile(file)],{type:'application/pdf'}),file.path.split('/').pop())
      const res = await fetch(origin+'/api/upload',{method:'POST',headers:{'X-PaperLens':'1'},body:data})
      if(!res.ok)throw Error(await res.text())
    }
    change.fire()
    log('Import submitted; monitoring analysis state')
  })
}
function deactivate() { clearInterval(statusTimer); log('Extension deactivated') }
module.exports={activate, deactivate}
