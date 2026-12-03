'use strict';
const stages = {waiting:'等待连接',authenticating:'正在核验身份',rejected:'身份或隔离条件未通过',connected:'已认证',ready:'公钥已下发',dispatched:'模型已下发',
  training:'正在本地训练',uploading:'正在上传密文',uploaded:'密文已接收',decrypting:'正在解密聚合值',
  aggregated:'已返回聚合值',evaluating:'正在验证',evaluated:'验证已回传',finishing:'结束确认中',
  finished:'完成',stopped:'作业已停止',failed:'失败',disconnected:'连接中断',running:'运行中'};
const seconds = x => x == null ? '—' : x.toFixed(3);
const bytes = x => x == null ? '—' : x.toLocaleString('zh-CN');
function showStations(jobs) {
  const picker=document.getElementById('stationJob'), selected=picker.value;
  picker.replaceChildren();
  for(const job of jobs) picker.add(new Option(job.dataset+' · '+job.job.slice(0,10)+' · '+(stages[job.state]||job.state),job.job));
  if(jobs.some(j=>j.job===selected))picker.value=selected;
  function paint() {
    const live=jobs.find(j=>j.job===picker.value);
    const body=document.getElementById('stationRows'), events=document.getElementById('stationEvents');
    body.replaceChildren(); events.replaceChildren();
    document.getElementById('stationSummary').textContent=live?'作业 '+live.job.slice(0,10)+' · '+stages[live.state]:'运行多进程作业后，这里将显示协调端收到的站点事件。';
    if(!live)return;
    for(const [id,s] of Object.entries(live.sites)){
      const t=s.traffic||{}, row=body.insertRow();
      const io=t.tx_socket_s==null?null:t.tx_socket_s+t.rx_socket_s;
      for(const v of [id,stages[s.state]||s.state,s.round||'—',bytes(t.tcp_rx),bytes(t.tcp_tx),seconds(t.handshake_s),seconds(io),seconds(t.rx_wait_s),seconds(s.upload_s)])row.insertCell().textContent=v;
      row.dataset.stage=s.state;
    }
    for(const e of (live.events||[]).slice(-12).reverse()){
      const li=document.createElement('li');
      li.textContent=new Date(e.time).toLocaleTimeString()+' · '+e.site+' · '+(e.round?'第 '+e.round+' 轮 · ':'')+(stages[e.state]||e.state);
      events.append(li);
    }
  }
  picker.onchange=paint;paint();
}

