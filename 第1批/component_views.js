'use strict';

function eventTable(events) {
 return events.length ? table(['时间','组件','事件'],events.map(e=>[date(e.time),escapeText(e.component),escapeText(e.message)])) : empty('尚无调度事件');
}

function matrixView(evaluation, test) {
 if (!evaluation) return empty('此任务没有保存验证集混淆矩阵。新版训练完成后会自动生成。');
 const matrix=evaluation.counts;
 const headings=['真实类别 ╲ 预测类别',...matrix.map((_,i)=>String(i)),'召回率'];
 return (test?'<div class="content"><h3>官方测试集 · 末轮精度 '+num(test.accuracy_pct)+'%</h3><p>'+num(test.samples)+' 张独立图像，训练结束后评估。</p></div>':'')+'<div class="content"><h3>验证集混淆矩阵</h3><p class="help">共 '+evaluation.samples+' 张图像。每格是样本数，颜色深浅表示该真实类别中被预测为该列的比例。</p>'+
 table(headings,matrix.map((row,i)=>{
  const n=row.reduce((a,b)=>a+b,0);
  return [String(i),...row.map(value=>'<span class="matrixCell" style="background:rgba(64,158,255,'+(n ? 0.08+0.62*value/n : 0)+')">'+value+'</span>'),n?num(100*row[i]/n)+'%':'—'];
 }))+'</div>';
}

function componentOutput(d) {
 const {r,ds,j,rows,q}=norm(d), points=d.points||[], last=points.at(-1);
 const events=(d.events||[]).filter(e=>e.component===stages.find(s=>s[0]===node)[1]);
 let body='';
 if(node==='reader'){
  body=kv([['数据集',ds.name],['验证样本',ds.validation],['数据文件 SHA-256',q.samples_sha256],['各客户端训练样本',r.counts?.join(' / ')]]);
 }else if(node==='transform'){
  body=kv([['输入',ds.id==='cifar10_full'?'32 × 32 RGB 图像':'28 × 28 单通道灰度图像'],['像素处理',ds.id==='cifar10_full'?'除以 255，按 RGB 通道标准化':ds.id==='mnist_full'?'除以 255，再按均值 0.1307、标准差 0.3081 归一化':ds.id==='fashion_full'||ds.id==='fashion'||(!ds.id&&q.preset?.dataset?.name==='Fashion-MNIST')?'除以 255，再按均值 0.2860、标准差 0.3530 归一化':'除以 255'],['标签','整数类别编号']]);
 }else if(node==='trainer'){
  body=kv([['模型',q.preset?.model?.name],['已记录轮数',rows.length],['最近一轮客户端训练时间（秒）',num(last?.train_s)]]);
  if(d.log.length)body+='<pre>'+escapeText(d.log.slice(-3).join('\n'))+'</pre>';
 }else if(node==='aggregation'){
  const sample=rows.at(-1);
  body=kv([['模式',mode(j.mode)],['最近一轮应用层字节',num(sample?.bytes)],['最近一轮认证上传',num(sample?.verified)],['最近一轮 CKKS 聚合时间（秒）',num(last?.aggregate_s)]]);
  body+=cryptoFlow(d);
  if(points.length)body+=table(['轮次','聚合耗时（秒）','应用层字节','认证上传'],points.slice(-5).map(p=>[p.round,num(p.aggregate_s),num(p.bytes),p.verified]));
 }else{
  body=matrixView(r.evaluation,r.official_test);
  if(j.state==='done')body+=downloadLinks(j.run);
 }
 return body+(events.length?eventTable(events):'');
}

function opsOutput(d) {
 if(output==='schedule'){
  $('outputPane').innerHTML='<div class="paper content">'+eventTable(d.events||[])+'</div>';return true;
 }
 if(output==='console'){
  $('outputPane').innerHTML='<div class="paper content"><h3>进程输出 · 最近 180 行</h3><pre class="rawlog">'+escapeText((d.console||[]).join('\n')||d.summary.reason||'尚无进程输出')+'</pre></div>';return true;
 }
 if(output==='evaluation'){
  $('outputPane').innerHTML='<div class="paper">'+matrixView(d.result?.evaluation,d.result?.official_test)+'</div>';return true;
 }
 return false;
}

document.addEventListener('click',async e=>{
 const button=e.target.closest('[data-retry]');
 if(!button)return;
 button.disabled=true;
 try{
  const data=await api('/retry/'+button.dataset.retry,{method:'POST',headers:{'X-Field':'start'}});
  output='schedule';location.hash='dashboard/'+data.run;
 }catch(error){notify(error.message);button.disabled=false;}
});
