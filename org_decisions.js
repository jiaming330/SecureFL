const voteNames={received:'已接收 · 核对中',ready:'已就绪',refused:'已拒绝'};
function participationPanel(j,central,sites){
  if(!j.contract)return '';
  const c=j.contract;
  let out='<details class="contract"><summary>任务数据合同 · '+esc(c.model)+'</summary><p>'+esc(c.input)+' · '+esc(c.transform)+'</p><p>'+c.labels.map((v,i)=>i+' = '+esc(v)).join('　')+'</p><small>'+esc(c.split)+'</small></details>';
  if(central){
    out+='<div class="row">'+j.sites.map(s=>'<span class="pill">'+esc(sites[s]?.name||s)+' · '+(voteNames[j.votes?.[s]]||'等待回执')+'</span>').join('')+'</div>';
    if(j.state==='待启动')out+='<small>状态监听 TCP '+esc(j.receipt_port)+'。无法直连时，可导入站点导出的签名回执。</small><input aria-label="导入签名回执" type="file" accept=".json" data-receipt="'+esc(j.id)+'">';
  }else if(j.receipt){
    out+='<p>'+ (j.ack?'中央端已确认收到本次决定。':'尚未收到中央端确认，可重新发送或转交签名回执。')+'</p>';
    if(!j.ack)out+=button('resend',j.id,'重新发送');
    out+=link('receipt/'+j.id,'导出本站签名回执');
  }
  return out;
}
document.addEventListener('change',e=>{
  const id=e.target.dataset.receipt;
  if(id&&e.target.files.length)act(async()=>{
    const f=e.target.files[0];
    if(f.size>8192)throw Error('回执过大');
    await post('import_receipt',{id,bundle:JSON.parse(await f.text())});
  })
});
function overview(s){
  const job=s.jobs[0];
  if(!job)return '尚无任务。';
  const progress=job.rounds_done||Math.max(0,...Object.values(job.live.sites||{}).map(v=>v.round||0));
  return '<strong>'+esc(job.name)+'</strong><div class="row overview">'+[
    ['参与机构',job.sites.length+' 家'],['任务状态',job.state],['进度',progress+' / '+job.rounds+' 轮'],
    ['末轮验证准确率',job.accuracy==null?'待交付':(100*job.accuracy).toFixed(2)+'%']
  ].map(([k,v])=>'<span><small>'+esc(k)+'</small><b>'+esc(v)+'</b></span>').join('')+'</div>';
}
