/* Chris: native AutoResearch companion. No framework, iframe or global CSS. */
(() => {
'use strict';
if(document.getElementById('chris-root'))return;
const scriptURL=new URL(document.currentScript.src);
const service=scriptURL.origin;
const apiBase=document.currentScript.dataset.apiPrefix||'/api/';
let TOKEN='__CHRIS_TOKEN__';
const css=document.createElement('link');css.rel='stylesheet';css.href=new URL('/chris_mascot.css',service);document.head.append(css);
const root=document.createElement('div');root.id='chris-root';root.dataset.open='false';
root.innerHTML=`
<button class="chris-launcher" id="chris-open" type="button" aria-label="打开 Chris 文献助手" aria-controls="chris-dialog" aria-expanded="false" title="Chris · 文献助手"><img src="${service}/mascot.png" alt="戴学士帽的 Chris 小猫"><span class="chris-launcher-label">Chris · 文献助手</span></button>
<section class="chris-dialog" id="chris-dialog" role="dialog" aria-labelledby="chris-title" aria-hidden="true" inert>
  <header class="chris-head"><div class="chris-avatar"><img src="${service}/mascot.png" alt=""></div><div><h2 class="chris-name" id="chris-title">Chris</h2><div class="chris-subtitle">你的科研助手 · 与当前任务同步</div></div><div class="status-pill" id="chris-pill" role="status"><i></i><span id="chris-status">连接中</span></div><button class="icon-btn" id="chris-close" type="button" aria-label="收起 Chris">×</button></header>
  <div class="chris-body">
    <div class="messages" id="chris-messages" role="log" aria-live="polite"><div class="msg chris">你好，我是 Chris，你的科研助手。\n可以帮你检索和整理文献，也能一起修改论文。每次修改都会先给你看预览。</div></div>
    <div class="chris-tools">
      <nav class="tabs chris-modes" aria-label="助手功能"><button type="button" data-view="library" class="active">文献助手</button><button type="button" data-view="workflow">阶段与修改</button></nav>
      <div id="chris-library">
        <nav class="tabs" aria-label="文献来源"><button type="button" class="active" data-tab="search">自动检索</button><button type="button" data-tab="paste">手动粘贴</button><button type="button" data-tab="bib">BibTeX</button></nav>
        <div id="chris-tab-search"><div class="field"><label for="chris-query">想找什么文献？</label><textarea id="chris-query" placeholder="例如：帮我找糖尿病风险预测相关论文" rows="2"></textarea></div><div class="row"><button type="button" class="btn primary" id="chris-search">开始检索</button><span class="small">每条检索式最多</span><input id="chris-maxResults" type="number" min="1" max="40" value="8" style="width:64px" aria-label="检索篇数"></div></div>
        <div id="chris-tab-paste" class="hidden"><div class="field"><label for="chris-paste">每行一篇：arXiv、DOI 或「作者, 标题, 年份」</label><textarea id="chris-paste" placeholder="arXiv:2305.12345&#10;作者, 标题, 2024"></textarea></div><button type="button" class="btn primary" id="chris-importPaste">解析并导入</button></div>
        <div id="chris-tab-bib" class="hidden"><div class="field"><label for="chris-bibFile">导入 .bib 文件</label><input id="chris-bibFile" type="file" accept=".bib,text/plain"></div><div class="field"><label for="chris-bibText">或粘贴 BibTeX</label><textarea id="chris-bibText" placeholder="@article{...}"></textarea></div><button type="button" class="btn primary" id="chris-importBib">解析 BibTeX</button></div>
        <div class="chris-section-head"><h3>文献清单</h3><span class="small" id="chris-paperCount">0 篇 · 已选 0</span></div>
        <div class="row chris-toolbar"><button type="button" class="btn" id="chris-all">全选</button><button type="button" class="btn" id="chris-none">反选</button><button type="button" class="btn" id="chris-add">新增一篇</button></div>
        <div id="chris-papers" class="grid"></div>
        <div class="row chris-action-row"><button type="button" class="btn primary" id="chris-confirm">确认选中文献</button><span class="small">补齐阅读字段后预览写入</span></div>
        <div class="notice">三种来源会合并去重。联网失败时保留原始题录；未读过的文献会明确标注。</div>
      </div>
      <div id="chris-workflow" class="hidden">
        <div class="row"><div class="field"><label for="chris-outDir">当前产物目录</label><input id="chris-outDir" type="text" value="out_chris" spellcheck="false"></div><button type="button" class="btn" id="chris-load">加载状态</button></div>
        <div class="field"><label for="chris-topic">研究主题</label><input id="chris-topic" type="text" placeholder="与主页面研究主题同步"></div>
        <details><summary>阶段产物与进度</summary><div class="stage-list" id="chris-stages"></div></details><div class="small" id="chris-delivery"></div>
        <div class="field"><label for="chris-stage">修改阶段</label><select id="chris-stage"><option value="auto">让 Chris 识别阶段</option><option value="spec">任务规格</option><option value="hypotheses">02 假设</option><option value="experiment">03 实验</option><option value="review">04 评审</option><option value="paper">论文局部</option></select></div>
        <div class="field"><label for="chris-editRequest">修改要求</label><textarea id="chris-editRequest" placeholder="例如：把相关工作第 2 段改得更简洁"></textarea></div>
        <div class="row"><div class="field"><label for="chris-section">章节关键词</label><input id="chris-section" type="text" placeholder="如：相关工作"></div><div class="field"><label for="chris-paragraph">段号，0 = 整节</label><input id="chris-paragraph" type="number" min="0" value="0"></div></div>
        <div class="field"><label for="chris-exact">或粘贴要修改的原文</label><textarea id="chris-exact" placeholder="原文需在论文中唯一出现"></textarea></div>
        <div class="row chris-action-row"><button type="button" class="btn primary" id="chris-edit">生成修改预览</button><button type="button" class="btn" id="chris-continue">继续缺失阶段</button><button type="button" class="btn danger" id="chris-undo">撤销最近修改</button></div>
        <details><summary>查看阶段产物原文</summary><div class="row chris-action-row"><select id="chris-artifact" aria-label="产物文件"></select><button type="button" class="btn" id="chris-readArtifact">读取产物</button></div><pre class="artifact-view" id="chris-artifactText">选择产物查看原文。</pre></details>
      </div>
      <div class="event-log" id="chris-events" aria-live="polite"></div><div id="chris-proposal"></div>
    </div>
  </div>
  <form class="chris-compose" id="chris-chatForm"><input id="chris-chatInput" type="text" autocomplete="off" aria-label="发送给 Chris 的消息" placeholder="告诉 Chris 你的需求…"><button type="submit" class="btn primary">发送</button></form>
</section>`;
document.body.append(root);
const $=id=>root.querySelector('#chris-'+id);
const dialog=$('dialog');
let papers=new Map(),removed=new Set(),currentJob=null,loadedOut='',statusLoading=false,manualDirectory=false;
function out(){return $('outDir').value.trim()||'out_chris'}
function say(text,who='chris'){const d=document.createElement('div');d.className='msg '+who;d.textContent=text;$('messages').append(d);$('messages').scrollTop=$('messages').scrollHeight}
function setStatus(s){$('status').textContent=s;const kind=/未连接|失败|需要处理|无法|无效|Failed|fetch/.test(s)?'failed':/处理中|连接中/.test(s)?'running':'done';$('pill').className='status-pill '+kind}
function escapeHtml(s){const d=document.createElement('div');d.textContent=String(s);return d.innerHTML}
function apiPath(path){return apiBase+path.replace(/^\/api\//,'')}
async function get(path){const r=await fetch(new URL(apiPath(path),service));const x=await r.json();if(!r.ok)throw Error(x.error||'请求失败');return x}
async function post(path,data){
  if(TOKEN.startsWith('__')){
    const script=await fetch(new URL('/chris_mascot.js',service),{cache:'no-store'}).then(r=>r.text());
    const token=script.match(/(?:const|let) TOKEN='([^']+)'/)?.[1];
    if(!token||token.startsWith('__'))throw Error('Chris 未连接');
    TOKEN=token;
  }
  const r=await fetch(new URL(apiPath(path),service),{method:'POST',headers:{'Content-Type':'application/json','X-Chris-Token':TOKEN},body:JSON.stringify({...data,out_dir:out()})});const x=await r.json();if(!r.ok)throw Error(x.error||'请求失败');return x
}
function syncContext(){
  const hostTopic=document.getElementById('topic');
  if(hostTopic&&document.activeElement!==$('topic')&&hostTopic.value.trim())$('topic').value=hostTopic.value.trim();
  if(!manualDirectory&&!currentJob){
    const directory=window.state?.dir||document.getElementById('openDir')?.value.trim()||new URLSearchParams(location.search).get('dir');
    if(directory&&directory!==out()){$('outDir').value=directory;say('已同步到自动研究结果：'+directory);load(true)}
  }
}
function toggle(force){
  const open=force??root.dataset.open!=='true';root.dataset.open=String(open);dialog.inert=!open;dialog.setAttribute('aria-hidden',String(!open));$('open').setAttribute('aria-expanded',String(open));
  if(open){syncContext();avoidObstacles();$('chatInput').focus({preventScroll:true})}else $('open').focus({preventScroll:true});
}
function avoidObstacles(){
  // Reserve the bottom strip for the host page's toasts and optional back-to-top.
  const launcher=$('open');launcher.style.bottom='';launcher.style.right='';dialog.style.bottom='';dialog.style.right='';dialog.style.height='';
  let box=launcher.getBoundingClientRect(),bottom=parseFloat(getComputedStyle(launcher).bottom),right=parseFloat(getComputedStyle(launcher).right);
  const obstacles=[...document.querySelectorAll('#toasts,#backToTop,#backTop,#toTop,.back-to-top,.scroll-top,[aria-label*="回到顶部"],[title*="回到顶部"]')];
  for(const el of obstacles){if(!el.getClientRects().length)continue;const rect=el.getBoundingClientRect();if(rect.width&&rect.height&&rect.left<box.right+12&&rect.right>box.left-12&&rect.top<box.bottom+12&&rect.bottom>box.top-12){bottom=Math.max(bottom,innerHeight-rect.top+12)}}
  const maxBottom=Math.max(16,innerHeight-box.height-90);
  if(bottom>maxBottom){right+=Math.min(350,innerWidth-box.width-40);bottom=Math.min(bottom,maxBottom)}
  launcher.style.bottom=bottom+'px';launcher.style.right=right+'px';
  dialog.style.bottom=(bottom+box.height+16)+'px';dialog.style.right=Math.min(right,Math.max(8,innerWidth-dialog.offsetWidth-8))+'px';
  dialog.style.height=Math.max(240,Math.min(820,innerHeight-bottom-box.height-40))+'px';
}
root.querySelectorAll('[data-view]').forEach(button=>button.onclick=()=>{
 root.querySelectorAll('[data-view]').forEach(b=>b.classList.toggle('active',b===button));
 $('library').classList.toggle('hidden',button.dataset.view!=='library');$('workflow').classList.toggle('hidden',button.dataset.view!=='workflow');
});
window.addEventListener('resize',avoidObstacles);
new MutationObserver(avoidObstacles).observe(document.getElementById('toasts')||document.createElement('div'),{childList:true,subtree:true});
function card(id,p){
  const d=document.createElement('article');d.className='paper card'+(p._selected!==false?' selected':'');d.dataset.id=id;
  d.innerHTML='<input type="checkbox" aria-label="选择文献"><h3></h3><p class="meta"></p><p class="abstract"></p><p class="warning"></p><details><summary>编辑全部题录字段</summary><div class="fields"></div></details><button class="btn danger remove" style="margin-top:8px">移除</button>';
  const title=d.querySelector('h3'),meta=d.querySelector('.meta');
  function summary(){title.textContent=p.title||'（待补标题）';meta.textContent=[p.authors,p.venue,p.year].filter(Boolean).join(' · ');d.querySelector('.abstract').textContent=(p.abstract||'').slice(0,180)}
  summary();d.querySelector('.warning').textContent=p.metadata_warning||'';
  const check=d.querySelector('input[type=checkbox]');check.checked=p._selected!==false;
  check.onchange=()=>{p._selected=check.checked;d.classList.toggle('selected',check.checked);count()};
  const labels={title:'标题',authors:'作者',venue:'期刊 / 会议',year:'年份',doi:'DOI',url:'网址',id:'编号',abstract:'摘要',role:'角色',gist_cn:'中文概要',fit_tier:'贴合度分档',llm_usable_in:'可用于章节'};
  for(const [key,label] of Object.entries(labels)){
    const wrap=document.createElement('label');wrap.textContent=label;
    const input=document.createElement(['abstract','gist_cn'].includes(key)?'textarea':'input');input.value=p[key]||'';
    input.oninput=()=>{p[key]=input.value;summary()};wrap.append(input);d.querySelector('.fields').append(wrap);
  }
  d.querySelector('.remove').onclick=()=>{removed.add(id);papers.delete(id);d.remove();count()};return d;
}
function count(){$('paperCount').textContent=papers.size+' 篇 · 已选 '+[...papers.values()].filter(p=>p._selected!==false).length}
function render(){const box=$('papers');box.replaceChildren();for(const [id,p] of papers)box.append(card(id,p));count()}
function merge(rows){for(const p of rows||[]){const id=p.id||p.url||p.title;if(id&&!papers.has(id)&&!removed.has(id)){p._selected=true;papers.set(id,p);$('papers').append(card(id,p))}}count()}
function events(job){$('events').innerHTML=(job.events||[]).slice(-80).map(e=>'<div class="event">'+escapeHtml(e.time+' · '+e.message)+'</div>').join('');merge(job.papers)}
async function poll(id){
  while(currentJob===id){const j=await get('/api/job?id='+encodeURIComponent(id));events(j);
    if(j.status==='done'){say(j.result?.message||'任务完成。');setStatus('已完成');showProposal(j.result);return}
    if(j.status==='failed')throw Error(j.error||'任务失败。');
    await new Promise(resolve=>setTimeout(resolve,700));
  }
}
async function start(path,data,message='Chris 正在处理，请稍候。'){
  if(currentJob){say('当前任务仍在运行。你可以继续勾选和编辑题录，完成后再提交。');return}
  currentJob='starting';$('outDir').disabled=true;
  try{say(message);setStatus('处理中');const j=await post(path,data);currentJob=j.job_id;await poll(currentJob)}
  catch(e){say(e.message);setStatus('需要处理')}
  finally{currentJob=null;$('outDir').disabled=false;await load(false)}
}
async function load(reset=false){
  if(statusLoading)return;statusLoading=true;const target=out();
  try{const x=await get('/api/status?out_dir='+encodeURIComponent(target));if(target!==out())return;
    if(reset||loadedOut!==target){papers=new Map();removed=new Set();render();merge(x.papers);loadedOut=target;$('proposal').replaceChildren()}
    $('stages').innerHTML=x.artifacts.map(a=>'<div class="stage '+(a.exists?'ok':'')+'"><b>'+escapeHtml(a.file)+'</b><span>'+(a.exists?'已存在':'待生成')+'</span></div>').join('');
    $('delivery').textContent=x.current+' '+(x.delivery.hint||'');$('undo').disabled=!x.can_undo;
    if(!$('artifact').options.length)for(const a of x.artifacts){const option=document.createElement('option');option.value=a.file;option.textContent=a.file;$('artifact').append(option)}
    if(!currentJob)setStatus('已连接');
  }catch(e){setStatus('Chris 未连接');$('delivery').textContent='Chris 未连接，请启动 python web/lit_chat.py。'}finally{statusLoading=false}
}
root.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>{root.querySelectorAll('[data-tab]').forEach(x=>x.classList.remove('active'));b.classList.add('active');['search','paste','bib'].forEach(t=>$('tab-'+t).classList.toggle('hidden',t!==b.dataset.tab))});
$('search').onclick=()=>start('/api/search',{query:$('query').value,max_results:$('maxResults').value},'Chris 正在整理英文检索词并抓取 arXiv。');
$('importPaste').onclick=()=>start('/api/import',{kind:'paste',text:$('paste').value},'Chris 正在逐条解析题录并补全可用元数据。');
$('importBib').onclick=()=>start('/api/import',{kind:'bibtex',text:$('bibText').value},'Chris 正在解析 BibTeX。');
$('bibFile').onchange=async e=>{try{const f=e.target.files[0];if(f){if(f.size>2000000)throw Error('BibTeX 文件请小于 2 MB。');$('bibText').value=await f.text()}}catch(err){say(err.message)}};
$('add').onclick=()=>merge([{id:'manual:'+crypto.randomUUID(),title:'',authors:'',year:'',abstract:''}]);
$('all').onclick=()=>{for(const p of papers.values())p._selected=true;render()};
$('none').onclick=()=>{for(const p of papers.values())p._selected=p._selected===false;render()};
$('confirm').onclick=()=>start('/api/confirm',{papers:[...papers.values()].filter(p=>p._selected!==false),topic:$('topic').value},'Chris 正在复用现有阅读 Agent 补齐字段，随后给你看写入预览。');
$('continue').onclick=()=>start('/api/continue',{topic:$('topic').value},'Chris 正在副本中执行缺失阶段，完成后请查看并应用。');
$('edit').onclick=()=>start('/api/edit',{stage:$('stage').value,request:$('editRequest').value,section:$('section').value,paragraph:$('paragraph').value,exact:$('exact').value},'Chris 正在生成修改预览。');
function showProposal(x){
  if(!x||!x.changes)return;const box=$('proposal');
  box.innerHTML='<div class="notice">'+escapeHtml((x.message||'预览已生成')+' '+(x.location||''))+'</div>'+x.changes.map(c=>'<details class="diff"><summary>'+escapeHtml(c.change+' · '+c.file)+(c.truncated?'（文本显示前 16000 字符）':'')+'</summary><p class="small">修改前</p><pre>'+escapeHtml(c.before||'（无文本 / 二进制产物）')+'</pre><p class="small">修改后</p><pre class="after">'+escapeHtml(c.after||'（无文本 / 已移除）')+'</pre></details>').join('')+'<button class="btn primary" id="apply">应用这次预览</button>';
  if(x.fragment){const compare=document.createElement('details');compare.className='diff';compare.open=true;compare.innerHTML='<summary>本次局部修改：前后对比</summary><pre>'+escapeHtml(x.fragment.before)+'</pre><pre class="after">'+escapeHtml(x.fragment.after)+'</pre>';box.insertBefore(compare,box.querySelector('#apply'))}
  const target=out();box.querySelector('#apply').onclick=async()=>{try{if(currentJob)throw Error('请等当前任务完成后再应用。');if(out()!==target)throw Error('目录已切换，请重新生成预览。');const r=await post('/api/apply',{proposal_id:x.proposal_id});say(r.message);await load(true)}catch(e){say(e.message)}};
  box.scrollIntoView({block:'nearest',behavior:'smooth'});
}
$('undo').onclick=async()=>{try{if(currentJob)throw Error('请等当前任务完成后再撤销。');say((await post('/api/undo',{})).message);await load(true)}catch(e){say(e.message)}};
$('open').onclick=()=>toggle();$('close').onclick=()=>toggle(false);
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&root.dataset.open==='true'){e.preventDefault();toggle(false)}});
$('chatForm').onsubmit=e=>{
  e.preventDefault();const q=$('chatInput').value.trim();if(!q)return;$('chatInput').value='';say(q,'user');$('editRequest').value=q;
  if(/^(继续|续跑|运行剩余)/.test(q))$('continue').click();
  else if(/^(撤销|回退)/.test(q))$('undo').click();
  else if(/^(找|搜索|检索)|帮我找|帮我搜/.test(q)){$('query').value=q;$('search').click()}
  else start('/api/edit',{stage:'auto',request:q,section:$('section').value,paragraph:$('paragraph').value,exact:$('exact').value},'Chris 正在识别要修改的阶段与位置。');
};
$('readArtifact').onclick=async()=>{try{const x=await get('/api/artifact?out_dir='+encodeURIComponent(out())+'&file='+encodeURIComponent($('artifact').value));$('artifactText').textContent=x.text||'该产物尚未生成。'}catch(e){say(e.message)}};
$('load').onclick=()=>load(true);$('outDir').oninput=()=>{manualDirectory=true};$('outDir').onchange=()=>load(true);syncContext();load(true);
setInterval(()=>{syncContext();if(!currentJob)load(false);if(root.dataset.open==='true')avoidObstacles()},3000);
if(new URLSearchParams(location.search).get('chris')==='open')toggle(true);

})();
