'use strict';
const $=id=>document.getElementById(id);
const escapeText=x=>String(x??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num=x=>Number.isFinite(x)?x.toLocaleString('zh-CN',{maximumFractionDigits:2}):'—';
const date=x=>x?new Date(x).toLocaleString('sv-SE'):'—';
const labels={done:'已完成',running:'训练中',failed:'失败',unconfirmed:'待核对',invalid:'核验失败',idle:'空闲'};
const mode=x=>x==='pqc'?'CKKS + 后量子认证':x==='ckks'?'CKKS':x==='plain'?'明文':'—';
const state=x=>'<span class="state '+(['failed','unconfirmed','invalid'].includes(x)?'warn':'')+'">'+escapeText(labels[x]||x)+'</span>';
const empty=x=>'<div class="empty">'+escapeText(x)+'</div>';
const title=(name,action='')=>'<div class="panelTitle"><h2>'+name+'</h2>'+action+'</div>';
const option=(key,label,selected)=>'<option value="'+escapeText(key)+'" '+(key===selected?'selected':'')+'>'+escapeText(label)+'</option>';
const kv=pairs=>'<dl class="kv">'+pairs.map(([k,v])=>'<dt>'+escapeText(k)+'</dt><dd>'+escapeText(v)+'</dd>').join('')+'</dl>';
const table=(headers,rows)=>'<div class="scroll"><table><thead><tr>'+headers.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const nameOf=row=>row.dataset_name||'Fashion-MNIST';
const secs=(start,end)=>start&&end?Math.max(0,Math.round((new Date(end)-new Date(start))/1000)):null;
let jobs=[],live={},detail=null,node='aggregation',output='logs',currentView='',selectedRun='',epoch=0,timer=0,preflight={},datasets=[],compared=null,archive=null;
const viewNames={dashboard:'作业仪表盘',detail:'作业详情',running:'运行中',jobs:'作业管理',compare:'任务对照',history:'实验归档'};
async function api(path,options){const res=await fetch(path,{cache:'no-store',...options});if(!res.ok){const body=await res.json().catch(()=>({}));throw Error(body.error||('请求失败 · HTTP '+res.status));}return res.json();}
function notify(text=''){$('alert').textContent=text;}
function tools(actions=''){return '<div class="actions">'+actions+'<button class="primary" data-act="create">＋ 新建作业</button></div>';}
function heading(name,sub,actions){return '<div class="toolbar"><h1>'+name+(sub?'<small>'+escapeText(sub)+'</small>':'')+'</h1>'+(actions||'')+'</div>';}
function runOptions(id,rows=jobs){return rows.map(r=>option(r.run,nameOf(r)+' · '+experimentName(r)+' · '+(r.rounds?r.rounds+' 轮':labels[r.state])+' · '+r.run.slice(0,8),id)).join('');}
function draw(canvas,paint){
 const box=canvas.getBoundingClientRect();if(!box.width||!box.height)return;
 const d=devicePixelRatio||1;canvas.width=box.width*d;canvas.height=box.height*d;
 const ctx=canvas.getContext('2d');ctx.scale(d,d);paint(ctx,box.width,box.height);
}
function gauge(el,pct){
 draw(el,(c,w,h)=>{const cx=w/2,r=Math.min(w*.51,h*2.25),cy=h*.78+r*.72;
 const start=-Math.PI*.76,end=-Math.PI*.24,arc=(rad,a,b,color,width)=>{c.beginPath();c.arc(cx,cy,rad,a,b);c.strokeStyle=color;c.lineWidth=width;c.stroke();};
 arc(r,start,end,'#e2e9f6',10);if(pct>0)arc(r,start,start+(end-start)*pct/100,'#91d074',10);
 c.font='10px Arial';c.textAlign='center';c.fillStyle='#758399';
 for(let i=0;i<=50;i++){const a=start+(end-start)*i/50;const outer=r+(i%5===0?17:11);c.beginPath();c.moveTo(cx+(r+7)*Math.cos(a),cy+(r+7)*Math.sin(a));c.lineTo(cx+outer*Math.cos(a),cy+outer*Math.sin(a));c.strokeStyle='#95a0af';c.lineWidth=1;c.stroke();if(i%5===0)c.fillText(String(i*2),cx+(outer+13)*Math.cos(a),cy+(outer+13)*Math.sin(a)+3);}
 c.font='600 24px Arial';c.fillStyle='#519a46';c.fillText(pct==null?'—':Math.round(pct)+' %',cx,h-10);
 });
}
const colors=['#409eff','#05bba5','#ecab50'];
function chart(el,series){
 draw(el,(c,w,h)=>{const l=40,r=w-16,t=16,b=h-25,max=Math.max(1,...series.map(s=>s.length));
 c.font='11px Arial';c.fillStyle='#718097';for(let v=0;v<=100;v+=25){let y=b-(b-t)*v/100;c.beginPath();c.moveTo(l,y);c.lineTo(r,y);c.strokeStyle='#e6ebf2';c.lineWidth=1;c.stroke();c.fillText(v+'%',2,y+4);}
 for(const [i,s] of series.entries()){c.beginPath();s.forEach((v,j)=>{let x=l+j*(r-l)/Math.max(1,max-1),y=b-(b-t)*v/100;if(j)c.lineTo(x,y);else c.moveTo(x,y);});c.lineWidth=2;c.strokeStyle=colors[i%3];c.stroke();if(s.length===1){c.beginPath();c.arc(l,b-(b-t)*s[0]/100,3,0,7);c.fillStyle=colors[i%3];c.fill();}}
 c.fillStyle='#718097';c.fillText('1',l,b+17);if(max>1)c.fillText('第 '+max+' 轮',r-44,b+17);
 });
}
const stages=[['reader','数据读取'],['transform','输入预处理'],['trainer','本地训练'],['aggregation','密文聚合'],['evaluation','模型评估']];
function graph(interactive){return '<div class="paper graph">'+stages.map(([id,text],i)=>(i?'<div class="connector"></div>':'')+'<button class="node '+(id==='aggregation'?'model ':'')+(interactive&&node===id?'sel ':'')+(' phase'+(['已完成','已有回执','已有轮次记录'].includes(stageStatus(id,detail))?'Done':stageStatus(id,detail)==='执行中'?'Active':stageStatus(id,detail).includes('失败')?'Alert':'Wait'))+'" data-node="'+id+'">'+(id==='aggregation'&&detail?.summary.mode==='plain'?'明文加权聚合':text)+'<small>'+stageStatus(id,detail)+'</small></button>').join('')+'</div>';}
function norm(d){const r=d.result||{},q=d.request||{},j=d.summary,rows=r.rounds||d.points||[],target=q.rounds||rows.length||0;
 const count=Math.max(rows.length,d.log.length);return {r,q,j,rows,target,count,pct:target&&(j.state==='done'||j.state==='running')?count*100/target:null,ds:r.dataset||q.dataset||{name:nameOf(j),validation:q.preset?.research_protocol?.validation_size}};}
function downloadLinks(id){return '<span class="actions"><a class="button small" href="/jobs/'+id+'/report" download>下载报告</a> <a class="button small" href="/jobs/'+id+'/model" download>下载模型</a></span>';}
function dashboard(d){
 const {r,q,j,rows,count,target,pct,ds}=norm(d),elapsed=secs(q.created_utc,d.terminal?.ended_utc||(j.state==='running'?new Date():null));
 const participants=[0,1,2].map(i=>'<div class="party"><div><small>逻辑参与方</small><strong>客户端 '+String(i+1).padStart(2,'0')+'</strong></div><div><small>本地训练样本</small><strong>'+num(r.counts?.[i])+' 张</strong></div></div>').join('');
 $('app').innerHTML=heading('作业仪表盘',ds.name,tools('<select id="chooseJob" aria-label="选择作业">'+runOptions(j.run)+'</select>'))+
 '<div class="boardgrid"><section class="panel">'+title('参与方信息','<span class="tag">单机模拟</span>')+'<div class="paper parties">'+participants+'</div></section><section class="panel">'+title('任务进度',state(j.state))+'<div class="paper gaugebox"><canvas id="gauge" aria-label="训练进度"></canvas><p>'+count+' / '+target+' 轮'+(elapsed!==null?'　·　已用 '+elapsed+' 秒':'')+'</p><a href="#detail/'+j.run+'" class="button outline small">查看详情 →</a></div></section><section class="panel">'+title('训练流程图','<a href="#detail/'+j.run+'">展开 ↗</a>')+graph(false)+'</section></div>'+
 '<section class="panel output"><div class="tabs">'+[['logs','算法日志'],['rounds','逐轮指标'],['receipts','认证回执'],['schedule','调度事件'],['console','进程日志'],['evaluation','分类评估']].map(([k,v])=>'<button class="tab '+(output===k?'on':'')+'" data-output="'+k+'">'+v+'</button>').join('')+'</div><div id="outputPane"></div></section>';
 $('chooseJob').onchange=e=>location.hash='dashboard/'+e.target.value;gauge($('gauge'),pct);if(j.state==='done')$('gauge').replaceWith(resultSummary(d));renderOutput(d);
}
function renderOutput(d){if(opsOutput(d))return;const {rows,j}=norm(d);
 if(output==='logs'){
 const lines=d.log.slice(-100).map((v,i)=>'<div class="logline"><span>'+String(i+1).padStart(3,'0')+'</span>'+escapeText(v)+'</div>').join('');
 $('outputPane').innerHTML='<div class="split"><div class="paper content"><h3>训练日志 <small> · '+d.log.length+' 条轮次输出</small></h3><div class="logs">'+roundOverview(d)+'</div><details><summary>完整轮次日志</summary>'+(lines||empty('此任务尚无可读取的训练日志'))+'</details></div><div class="paper content"><h3>验证精度</h3>'+(rows.length?'<canvas class="chart" id="acc"></canvas><div class="legend"><i class="dot" style="background:#409eff"></i> 验证精度（%）　·　'+rows.length+' 轮</div>':empty('首轮指标写入后显示曲线'))+'</div></div>';
 if($('acc'))chart($('acc'),[rows.map(r=>r.accuracy)]);return;}
 if(output==='rounds'){$('outputPane').innerHTML='<div class="paper scroll roundtable">'+(rows.length?table(['轮次','验证精度','应用层字节','认证上传'],rows.map(r=>[r.round,num(r.accuracy)+'%',num(r.bytes)+' B',r.verified])):empty('尚无已核验的逐轮结果'))+'</div>';return;}
 const receipts=rows.flatMap(r=>(r.messages||[]).map(m=>[r.round,escapeText(m.message_type),escapeText(m.client_id??'—'),escapeText(m.session_id??'—'),num(m.serialized_bytes)+' B']));
 $('outputPane').innerHTML='<div class="paper scroll roundtable">'+(receipts.length?table(['轮次','消息类型','客户端','会话','应用层字节'],receipts):empty('此任务没有已归档的认证消息回执'))+'</div>';
}
function details(d){
 const {r,q,j,rows,ds,target}=norm(d),preset=q.preset||{},exp=q.experiment,chosen=stages.find(s=>s[0]===node);
 const groups={reader:{dataset:ds,client_samples:r.counts},transform:{input_shape:ds.shape?.length===3?[ds.shape[2],ds.shape[0],ds.shape[1]]:[1,...(ds.shape||[28,28])],tensor_dtype:'float32'},trainer:{model:preset.model,training:{...preset.training,rounds:target},seed:preset.seed},aggregation:{algorithm:experimentName(j),mode:j.mode,ckks:j.mode==='plain'?null:preset.ckks,transport:j.mode==='pqc'?preset.research_transport:null,budget:exp?.algorithm==='adaptive'?'3–6 packs':(exp?.percent??20)+'%'},evaluation:{validation_size:ds.validation,completed_rounds:rows.length,last_validation_pct:rows.at(-1)?.accuracy,model_sha256:r.sha256}};
 $('app').innerHTML=heading('作业详情',ds.name,tools('<a class="button" href="#dashboard/'+j.run+'">返回仪表盘</a>'))+'<div class="detailgrid"><section class="panel">'+title('作业摘要',state(j.state))+kv([['作业 ID',j.run],['执行环境','单机 · 3 个逻辑参与方'],['数据集',ds.name],['算法',experimentName(j)],['安全模式',mode(j.mode)],['目标轮数',target],['提交时间',date(q.created_utc)],['进程开始',date(j.started_utc)],['来源作业',q.retry_of],['结束时间',date(d.terminal?.ended_utc)]])+(j.reason?'<p>'+escapeText(j.reason)+'</p>':'')+'</section><section class="panel">'+title('作业输出','<small>点击组件查看参数</small>')+graph(true)+'</section><section class="panel">'+title('组件参数','<span class="tag">'+chosen[1]+'</span>')+'<div class="params">'+Object.entries(groups[node]).map(([k,v])=>'<details open><summary>'+escapeText(k)+'</summary><pre>'+escapeText(JSON.stringify(v,null,2))+'</pre></details>').join('')+'</div></section></div><section class="panel output">'+title(chosen[1]+' · 组件输出')+'<div class="paper content">'+componentOutput(d)+'</div></section><section class="panel output">'+title('任务记录',j.state==='done'?downloadLinks(j.run):'')+'<div id="outputPane"></div></section>';
 renderOutput(d);
}
function jobsView(){
 $('app').innerHTML=heading('作业管理',jobs.length+' 个本地任务',tools('<button data-act="refresh">刷新</button>'))+'<section class="panel"><div class="filters"><input id="search" placeholder="搜索任务 ID 或数据集" aria-label="搜索作业"><select id="filter" aria-label="任务状态"><option value="">全部状态</option>'+Object.entries(labels).filter(([k])=>k!=='idle').map(([k,v])=>option(k,v)).join('')+'</select></div><div id="list" class="paper"></div></section>';
 function filter(){const term=$('search').value.trim().toLowerCase(),status=$('filter').value;
 const rows=jobs.filter(j=>(!status||j.state===status)&&(j.run+' '+nameOf(j)).toLowerCase().includes(term));
 $('list').innerHTML=rows.length?table(['作业 ID','数据集','参与角色','安全模式','状态','已核验轮数','提交时间','进程开始','结束时间','操作'],rows.map(j=>['<a class="mono" href="#detail/'+j.run+'">'+escapeText(j.run)+'</a>',escapeText(nameOf(j)),'3 个逻辑客户端 / 聚合端',mode(j.mode),state(j.state),num(j.rounds),date(j.created_utc),date(j.started_utc),date(j.ended_utc),'<a href="#dashboard/'+j.run+'">仪表盘</a>'+(j.state==='failed'?' <button class="link" data-retry="'+j.run+'">按原配置重试</button>':'')])):empty('没有匹配的作业');}
 $('search').oninput=filter;$('filter').onchange=filter;filter();
}
function runningView(){
 const active=live.state==='running';
 const latest=jobs.filter(j=>j.state!=='running').slice(0,4);
 const progress=active?Math.round(100*live.completed_rounds/live.target_rounds):0;
 const action=active?'<a class="button primary" href="#dashboard/'+live.run+'">查看训练进度 →</a>':'<button class="primary" data-act="create">＋ 新建训练作业</button>';
 const meter=active?'<progress max="100" value="'+progress+'"></progress>':'';
 $('app').innerHTML=heading('训练工作台','', '<a class="button" href="#jobs">全部作业 →</a>')+
 '<section class="runhero"><div><span class="runstatus">'+(active?'训练中':'本机空闲')+'</span><h2>'+(active?'正在执行联合训练':'开始一次联合训练')+'</h2><p>'+(active?'已完成 '+live.completed_rounds+' / '+live.target_rounds+' 轮':'选择本机数据集、训练轮数和安全模式。')+'</p>'+meter+action+'</div>'+
 '<dl class="runfacts"><dt>部署方式</dt><dd>单机模拟</dd><dt>参与方</dt><dd>3 个逻辑客户端</dd><dt>训练轮数</dt><dd>1–100 轮</dd></dl></section>'+
 '<section class="panel output">'+title('最近作业')+'<div class="paper">'+(latest.length?table(['数据集','作业 ID','轮数','状态','提交时间'],latest.map(j=>[escapeText(nameOf(j)),'<a href="#dashboard/'+j.run+'">'+escapeText(j.run.slice(0,12))+'</a>',num(j.rounds),state(j.state),date(j.created_utc)])):empty('完成首次训练后，可在这里查看结果。'))+'</div></section>';
}
function compareView(){
 const list=jobs.filter(j=>j.state==='done'&&!j.legacy),pair=list.flatMap(a=>list.filter(b=>a.experiment?.algorithm==='full'&&b.experiment?.algorithm==='def'&&b.mode===a.mode&&a.rounds===b.rounds&&a.samples_sha256&&a.samples_sha256===b.samples_sha256).map(b=>[a,b]))[0];
 $('app').innerHTML=heading('任务对照','同数据、同划分、同学习设置与同轮数',tools())+'<section class="panel">'+title('选择作业')+'<div class="paper content fields"><label>参照　<select id="ref">'+runOptions(pair?.[0].run||list[0]?.run,list)+'</select></label><label>对照　<select id="cand">'+runOptions(pair?.[1].run||list[1]?.run,list)+'</select></label><button class="primary" id="pair" '+(list.length<2?'disabled':'')+'>核对并比较</button></div></section><div id="comp"></div>';
 compared=null;const reset=()=>{compared=null;$('comp').replaceChildren();};$('ref').onchange=reset;$('cand').onchange=reset;
 $('pair').onclick=async()=>{const a=$('ref').value,b=$('cand').value;reset();
 try{const data=await api('/compare/'+a+'/'+b);if(!$('ref')||a!==$('ref').value||b!==$('cand').value)return;
 compared=data;const x=data.reference,y=data.candidate,z=data.candidate_minus_reference;
 $('comp').innerHTML='<section class="panel output">'+title('配对结果','<button class="small" id="exportPair">导出 JSON</button>')+'<div class="paper">'+table(['指标','参照','对照','对照减参照'],[['算法 / 模式',experimentName(x)+' / '+mode(x.mode),experimentName(y)+' / '+mode(y.mode),'—'],['末轮验证精度',num(x.final_accuracy_pct)+'%',num(y.final_accuracy_pct)+'%',num(z.final_accuracy_pp)+' pp'],['相对参照的应用层节省','—','—',num(z.saving_pct)+'%'],['累计应用层字节',num(x.total_application_bytes),num(y.total_application_bytes),num(z.application_bytes)],['认证上传数',x.total_verified_uploads,y.total_verified_uploads,z.verified_uploads]])+'</div><p class="help">'+escapeText(data.cost_scope)+'</p></section><section class="panel output">'+title('逐轮记录')+'<div class="paper scroll roundtable">'+table(['轮次','任务','验证精度','应用层字节','认证上传'],x.rounds.flatMap((r,i)=>[[r,'参照'],[y.rounds[i],'对照']].map(([v,t])=>[v.round,t,num(v.accuracy_pct)+'%',num(v.application_bytes),v.verified_uploads])))+'</div></section>';
 $('exportPair').onclick=()=>save('compare_'+a+'_'+b+'.json',JSON.stringify(data,null,2),'application/json');
 }catch(e){if($('comp'))$('comp').textContent=e.message;}};
}
function save(name,text,type){const url=URL.createObjectURL(new Blob([text],{type}));const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
function historyView(data){
 $('app').innerHTML=heading('实验归档','10 个模拟客户端 · 六组正式实验',tools())+'<section class="panel">'+title('50 轮实验结果','<div class="actions"><select id="archiveDs" aria-label="归档数据集"><option value="fmnist">Fashion-MNIST</option><option value="cifar10">CIFAR-10</option></select><button id="archiveSave">导出 CSV</button></div>')+'<div id="archiveTable" class="paper"></div><div class="paper content"><h3>验证精度</h3><canvas class="chart" id="archiveChart"></canvas><div class="legend">蓝 · 明文全量　 青 · 全量 CKKS　 黄 · 压缩 CKKS + EF</div></div></section><section class="panel output">'+title('归档验证记录')+'<div class="paper content">'+data.evidence.map(e=>'<details><summary>'+escapeText(e.title)+'</summary><pre>'+escapeText(e.text)+'</pre></details>').join('')+'</div></section>';
 const names=['明文全量','全量 CKKS','压缩 CKKS + EF'];
 function render(){const rows=data.rows.filter(r=>r.case_id.startsWith($('archiveDs').value+'_'));
 $('archiveTable').innerHTML=table(['方法','训练轮数','测试精度','累计应用字节','CKKS 加密 / 聚合 / 解密（秒）'],rows.map((r,i)=>[names[i],escapeText(r.formal_rounds),escapeText(r.official_test_accuracy_pct)+'%',num(+r.total_application_bytes),[r.ckks_encrypt_time_s,r.ckks_aggregate_time_s,r.ckks_decrypt_time_s].map(x=>num(+x)).join(' / ')]));
 archiveInterpretation(rows);chart($('archiveChart'),rows.map(r=>r.curve));$('archiveSave').onclick=()=>{const keys=['case_id','formal_rounds','official_test_accuracy_pct','total_application_bytes','ckks_encrypt_time_s','ckks_aggregate_time_s','ckks_decrypt_time_s','model_final_sha256'];save($('archiveDs').value+'.csv',[keys.join(','),...rows.map(r=>keys.map(k=>r[k]).join(','))].join('\r\n'),'text/csv');};}
 $('archiveDs').onchange=render;render();
}
async function route(){
 const seq=++epoch;clearTimeout(timer);notify();
 const fallback=location.pathname.endsWith('compare.html')?'compare':location.pathname.endsWith('history.html')?'history':'dashboard';
 const [v,id,panel]=location.hash.slice(1).split('/');currentView=Object.hasOwn(viewNames,v)?v:fallback;
 $('where').textContent=viewNames[currentView];document.querySelectorAll('nav a').forEach(a=>a.classList.toggle('active',a.hash==='#'+(currentView==='detail'?'jobs':currentView)));
 try{
 const [records,status]=await Promise.all([api('/jobs'),api('/status')]);if(seq!==epoch)return;jobs=records;live=status;
 if(currentView==='jobs')jobsView();
 else if(currentView==='running')runningView();
 else if(currentView==='compare')compareView();
 else if(currentView==='history'){archive=archive||await api('/archive.json');if(seq===epoch)historyView(archive);}
 else{
 selectedRun=id||(live.state==='running'?live.run:jobs[0]?.run);
 if(!selectedRun){$('app').innerHTML=heading('作业仪表盘','本机工作台',tools())+empty('暂无任务，可新建训练作业。');return;}
 if(!/^[0-9a-f]{32}$/.test(selectedRun))throw Error('无效的作业 ID');
 const data=await api('/jobs/'+selectedRun+'/detail');if(seq!==epoch)return;detail=data;
 if(currentView==='detail'&&stages.some(s=>s[0]===panel))node=panel;
 if(currentView==='dashboard'&&['evaluation','logs','rounds','receipts','console','schedule'].includes(panel))output=panel;
 if(currentView==='detail')details(data);else dashboard(data);
 }
 if(seq===epoch&&((currentView==='running'&&!$('create').open)||(['dashboard','detail'].includes(currentView)&&detail?.summary.state==='running')))timer=setTimeout(route,1800);
 }catch(e){if(seq===epoch){$('app').innerHTML=heading(viewNames[currentView],'','<button data-act="refresh">重试</button>');notify(e.message);}}
}
document.addEventListener('click',e=>{
 const a=e.target.closest('[data-act],[data-node],[data-output]');if(!a)return;
 if(a.dataset.act==='create'){openCreate();return;}if(a.dataset.act==='refresh'){route();return;}
 if(a.dataset.node){node=a.dataset.node;location.hash='detail/'+selectedRun+'/'+node;}
 if(a.dataset.output){output=a.dataset.output;location.hash='dashboard/'+selectedRun+'/'+output;dashboard(detail);}
});
function describeDataset(){const d=datasets.find(x=>x.id===$('dataset').value);$('datasetInfo').textContent=d?(d.test?'完整公开数据集':'本地数据集')+' · '+(d.samples-d.validation).toLocaleString()+' 张训练 / '+d.validation.toLocaleString()+' 张验证'+(d.test?' / '+d.test.toLocaleString()+' 张独立测试':'')+' · '+(d.model||'MLP'):'';}
async function loadData(select){
 datasets=await api('/datasets');
 const field=$('dataset'), previous=select||field.value;
 field.replaceChildren();
 const groups=new Map();
 for(const d of datasets){
  const group=['fashion_full','cifar10_full'].includes(d.id)?'论文主实验':d.test?'其他公开基准':d.id==='patterns'?'快速测试':'本机导入';
  if(!groups.has(group)){const opt=document.createElement('optgroup');opt.label=group;field.append(opt);groups.set(group,opt);}
  groups.get(group).append(new Option(d.id==='patterns'?'几何纹理 · 240 张':d.name,d.id));
 }
 if(datasets.some(d=>d.id===previous))field.value=previous;
 describeDataset();
}
let formVersion=0, formTimer=0, submitting=false, trainingBusy=false;
function showLaunch(message,kind){
 $('launchInfo').textContent=message;
 $('launchInfo').dataset.kind=kind;
 $('launch').disabled=kind!=='ready';
}
function updateLaunch(){
 if(submitting)return;
 if(trainingBusy)return showLaunch('已有作业正在训练。完成后，此按钮会自动开放。','wait');
 if(!preflight.available)return showLaunch('正在检查本机训练环境…','wait');
 if(!preflight.available[$('mode').value]){
  const names={storage:'结果目录',workload:'训练器与输入',ckks:'CKKS 运算',pqc:'后量子认证'};
  const failed=Object.entries(preflight.checks).filter(([k,c])=>!c.passed&&(k!=='pqc'||$('mode').value==='pqc')).map(([k])=>names[k]);
  $('diagnostics').open=true;
  return showLaunch('环境预检未通过：'+failed.join('、')+'。修复依赖后重启工作台。','error');
 }
 if(!$('dataset').value)return showLaunch('请选择训练数据集。','wait');
 if(!$('rounds').validity.valid)return showLaunch('请输入 1 至 100 之间的整数轮数。','wait');
 showLaunch('可以开始训练 · '+$('rounds').value+' 轮 · '+mode($('mode').value),'ready');
}
async function refreshForm(version,initial=false){
 clearTimeout(formTimer);
 try{
  const [report,status]=await Promise.all([api('/preflight'),api('/status'),initial?loadData():Promise.resolve()]);
  if(version!==formVersion||!$('create').open)return;
  preflight=report;trainingBusy=status.state==='running';
  const names={workload:'训练器与输入',ckks:'CKKS 运算',pqc:'后量子认证',storage:'结果目录与磁盘'};
  $('preflight').textContent=Object.entries(report.checks).map(([k,c])=>(names[k]||k)+'　'+(c.passed?'通过':c.detail+' '+c.action)).join('\n');
  syncOptions();
  updateLaunch();
 }catch(e){
  if(version!==formVersion)return;
  preflight={};showLaunch('无法读取本机服务。请检查启动窗口，再点「重新读取状态」。','error');
 }
 if(version===formVersion&&$('create').open)formTimer=setTimeout(()=>refreshForm(version,!$('dataset').options.length),3000);
}
function openCreate(){
 const version=++formVersion;
 preflight={};trainingBusy=false;submitting=false;
 $('diagnostics').open=false;$('create').showModal();showLaunch('正在读取本机环境…','wait');
 refreshForm(version,true);
}
$('create').addEventListener('close',()=>{formVersion++;clearTimeout(formTimer);if(currentView==='running')route();});
$('recheck').onclick=()=>refreshForm(++formVersion,!$('dataset').options.length);
$('rounds').oninput=$('mode').onchange=updateLaunch;
document.querySelector('.roundPresets').onclick=e=>{
 const button=e.target.closest('[data-rounds]');
 if(button){$('rounds').value=button.dataset.rounds;updateLaunch();}
};
$('copy').onclick=async()=>{try{await navigator.clipboard.writeText(JSON.stringify(preflight,null,2));$('copy').textContent='已复制';}catch{$('preflight').textContent=JSON.stringify(preflight,null,2);}};
$('close').onclick=$('cancel').onclick=()=>$('create').close();
$('dataset').onchange=()=>{describeDataset();syncOptions();updateLaunch();};
$('importBtn').onclick=async()=>{const name=$('importName').value.trim(),file=$('importFile').files[0];
 if(!file||!name||file.size>12*1024*1024){$('importInfo').textContent='请填写名称，并选择 12 MiB 以内的 NPZ 文件。';return;}
 $('importBtn').disabled=true;try{const d=await api('/datasets',{method:'POST',headers:{'X-Field':'start','X-Dataset-Name':encodeURIComponent(name)},body:file});await loadData(d.id);$('importInfo').textContent='校验通过，已选中此数据集。';}catch(e){$('importInfo').textContent=e.message;}finally{$('importBtn').disabled=false;}};
$('createForm').onsubmit=async e=>{e.preventDefault();if(submitting||$('launch').disabled)return;submitting=true;showLaunch('正在提交训练作业…','wait');
 try{const data=await api('/start/'+$('rounds').valueAsNumber+'/'+$('mode').value,{method:'POST',headers:{'X-Field':'start','X-Dataset':$('dataset').value,'X-Algorithm':$('algorithm').value,'X-Keep':$('keep').value}});$('create').close();output='logs';location.hash='dashboard/'+data.run;}
 catch(err){submitting=false;clearTimeout(formTimer);showLaunch('提交失败：'+err.message+'。请重新读取状态后再试。','error');}
};
window.addEventListener('hashchange',route);
window.addEventListener('resize',()=>{if($('gauge')&&detail&&currentView==='dashboard')gauge($('gauge'),norm(detail).pct);if($('acc')&&detail)chart($('acc'),[norm(detail).rows.map(r=>r.accuracy)]);});
route();
