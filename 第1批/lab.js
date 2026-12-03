'use strict';
const algorithms={plain:'明文 FedAvg',full:'全量 CKKS',sparse:'稀疏 CKKS',ef:'稀疏 + 标准 EF',def:'稀疏 + DEF λ0.3',adaptive:'自适应预算 + EF'};
function experimentName(row){return algorithms[row.experiment?.algorithm]||'历史配置';}
function syncOptions(){
 const field=$('algorithm'),modeField=$('mode'),dataset=$('dataset').value;
 const adaptive=Array.from(field.options).find(o=>o.value==='adaptive');
 adaptive.disabled=!['fashion_full','cifar10_full'].includes(dataset);
 if(adaptive.disabled&&field.value==='adaptive')field.value='def';
 const a=field.value,allowed=a==='plain'?['plain']:a==='full'?['ckks']:['ckks','pqc'];
 for(const opt of modeField.options)opt.disabled=!allowed.includes(opt.value)||!preflight.available?.[opt.value];
 if(!allowed.includes(modeField.value)||!preflight.available?.[modeField.value])modeField.value=allowed.find(k=>preflight.available?.[k])||allowed[0];
 $('keepLabel').hidden=['plain','full','adaptive'].includes(a);
 $('algoNote').textContent=a==='adaptive'?'依据前面轮次的公共验证损失，在 3–6 个 Pack 间调整。仅适用于完整版 Fashion-MNIST 与 CIFAR-10。':a==='full'||a==='plain'?'每轮保留全部参数。':'目标比例 '+$('keep').value+'% · 按整块取整，实际上传率见逐轮指标。';
}
document.addEventListener('DOMContentLoaded',()=>{
 $('copyConfig').onclick=async()=>{
  const a=$('algorithm').value, config={dataset:$('dataset').value,algorithm:a,mode:$('mode').value,rounds:$('rounds').valueAsNumber};
  if(a==='adaptive')config.pack_budget=[3,6];else config.keep_percent=['plain','full'].includes(a)?100:Number($('keep').value);
  try{await navigator.clipboard.writeText(JSON.stringify(config,null,2));$('copyConfig').textContent='配置已复制';}catch{$('algoNote').textContent=JSON.stringify(config);}
 };
 for(const id of ['algorithm','keep'])$(id).onchange=()=>{syncOptions();updateLaunch();};
});
function archiveInterpretation(rows){
 const full=rows.find(x=>x.case_id.endsWith('ckks_full')),sparse=rows.find(x=>x.case_id.endsWith('adaptive_ef'));
 if(!full||!sparse)return;
 const gap=Number(full.official_test_accuracy_pct)-Number(sparse.official_test_accuracy_pct);
 $('archiveTable').insertAdjacentHTML('beforeend','<p class="archiveNote">相对全量 CKKS，压缩配置的应用层字节减少 <b>'+num(100*(1-sparse.total_application_bytes/full.total_application_bytes))+'%</b>，独立测试精度下降 <b>'+num(gap)+' 个百分点</b>。该对照同时改变压缩与反馈配置，无法仅凭此表定位原因。<br>此表记录 10 个模拟客户端、50 轮；归档 C3 恢复验收标记为 '+escapeText(sparse.C3_passed)+'。本机新作业使用 3 个逻辑客户端。</p>');
}
function stageStatus(id,d){
 if(!d)return '';
 const events=d.events||[],done=d.summary.state==='done',seen=name=>events.some(e=>e.component===name);
 if(done)return '已完成';
 if((id==='reader'&&seen('数据读取'))||(id==='transform'&&seen('输入预处理'))||(id==='evaluation'&&seen('模型评估')))return '已有回执';
 if(d.summary.state==='failed')return '任务失败 · 查日志';
 if((d.points||[]).length&&['trainer','aggregation','evaluation'].includes(id))return '已有轮次记录';
 return id==='trainer'&&seen('本地训练')?'执行中':'待记录';
}
function roundOverview(d){
 const points=d.points||[];
 return points.length?table(['轮','验证精度','上传率','轮耗时（秒）'],points.map(p=>[p.round,num(p.accuracy)+'%',num(p.mean_upload_ratio*100)+'%',num(p.round_total_time_s)])):empty('尚无逐轮测量。');
}
function resultSummary(d){
 const el=document.createElement('div'),r=d.result||{},points=d.points||[];
 const total=points.reduce((s,p)=>s+(p.ckks_encrypt_time_s||0)+p.aggregate_s,0);
 el.className='finishedStats';el.innerHTML=kv([[r.official_test?'独立测试精度':'末轮验证精度',num(r.official_test?.accuracy_pct??r.rounds?.at(-1)?.accuracy)+'%'],['累计应用层字节',num((r.rounds||[]).reduce((s,p)=>s+p.bytes,0))+' B'],['CKKS 加密 + 聚合',d.summary.mode!=='plain'&&points.length?num(total)+' 秒':'—']]);return el;
}
function cryptoFlow(d){
 const p=(d.points||[]).at(-1),plain=d.summary.mode==='plain',a=d.request?.experiment?.algorithm;
 const sparse=!plain&&a!=='full',clients=p?.clients||[];
 let html='<div class="cryptoFlow"><h3>聚合路径'+(p?' · 最近记录第 '+p.round+' 轮':'')+'</h3><div class="clientLanes">';
 for(let i=0;i<3;i++){
  const m=clients.find(c=>Number(c.client_id)===i);
  html+='<details><summary>客户端 '+(i+1)+'</summary><p>'+(sparse?experimentName(d.summary):'全量更新')+' → '+(plain?'明文上传':'CKKS 加密上传')+'</p>'+kv([['Pack 数',m?.selected_pack_count],['密文序列化字节',num(m?.ckks_ciphertext_bytes)],['加密毫秒',num(m?.ckks_encrypt_ms)]])+'</details>';
 }
 html+='</div><p class="mergeLine">↓　'+(plain?'按样本权重聚合 → 更新全局模型':'密文加权聚合 → 受信角色解密 → 更新全局模型')+'</p>';
 if(!plain&&p)html+=kv([['活跃 Pack（聚合并集）',p.support_active_packs],['加密 / 聚合 / 解密（秒）',[p.ckks_encrypt_time_s,p.aggregate_s,p.ckks_decrypt_time_s].map(num).join(' / ')],['解密聚合绝对误差 L2',p.ckks_absolute_error_l2?.toExponential(3)],['聚合密文字节',num(p.aggregate_ciphertext_bytes)],['公共预算决策',p.budget_action]]);
 return html+'<small>单机逻辑角色；逐客户端密文大小取自安全传输回执。缺失的观测显示为 —。</small></div>';
}
