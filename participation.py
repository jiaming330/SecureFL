"""Per-job mutually authenticated participation messages with signed file fallback."""
import base64
import hashlib
import json
import socket
import threading
import pq_station as pq
from contextlib import closing
from cryptography import x509
from cryptography.hazmat.primitives import hashes,serialization
from cryptography.hazmat.primitives.asymmetric import ec
from site_transport import SERVER,tls,digest
from role_observer import snapshot

def contract(job):
    dataset=job["dataset"]
    labels={
        "mnist_full":list("0123456789"),
        "fashion_full":"T恤 长裤 套衫 连衣裙 外套 凉鞋 衬衫 运动鞋 包 短靴".split(),
        "kmnist_full":"お き す つ な は ま や れ を".split(),
        "cifar10_full":"飞机 汽车 鸟 猫 鹿 狗 青蛙 马 船 卡车".split(),
        "patterns":["几何纹理样例标签 0","几何纹理样例标签 1","几何纹理样例标签 2"]}[dataset]
    normalization={"mnist_full":"(x−0.1307)/0.3081","fashion_full":"(x−0.2860)/0.3530",
                   "cifar10_full":"RGB 逐通道减 [0.4914,0.4822,0.4465] 再除 [0.2470,0.2435,0.2616]"}.get(dataset,"保持 [0,1] 数值")
    return dict(model=job["model"],input="32×32×3 RGB" if dataset=="cifar10_full" else "28×28 灰度",
                transform="uint8 除以 255 得 x；"+normalization,labels=labels,split="站点内按图像划分约 90% 训练、10% 验证")

def wire(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":")).encode()

def identity(job):
    return hashlib.sha256(wire(job)).hexdigest()

def signed(kit,decision):
    spec=json.loads((kit/"kit.json").read_bytes())
    msg=dict(job=spec["job"]["id"],site=spec["role"],binding=identity(spec["job"]),decision=decision)
    key=serialization.load_pem_private_key((kit/"key.pem").read_bytes(),None)
    return dict(message=msg,signature=base64.b64encode(key.sign(wire(msg),ec.ECDSA(hashes.SHA256()))).decode(),
                pq_signature=pq.signed(kit,b"/decision",wire(msg)))

class Inbox:
    def __init__(self,folder,job):
        self.folder,self.job=folder,job
        self.lock=threading.Lock()
        self.path=folder/"participation.json"
        self.states=json.loads(self.path.read_bytes()) if self.path.exists() else {}

    def record(self,doc,peer=None):
        msg=doc["message"];site=msg["site"];decision=msg["decision"]
        if (site not in self.job["sites"] or decision not in ("received","ready","refused") or
            msg!=dict(job=self.job["id"],binding=identity(self.job),site=site,decision=decision)):
            raise ValueError("回执任务、名单或合同不匹配")
        cert=x509.load_pem_x509_certificate((self.folder/site/"cert.pem").read_bytes())
        pin=cert.fingerprint(hashes.SHA256()).hex()
        if self.job["certificates"][site]!=pin or (peer is not None and peer!=pin):
            raise ValueError("站点身份不符")
        cert.public_key().verify(base64.b64decode(doc["signature"],validate=True),wire(msg),ec.ECDSA(hashes.SHA256()))
        pq.verify(pq.public(cert),b"/decision",wire(msg),doc["pq_signature"])
        with self.lock:
            previous=self.states.get(site)
            if previous and previous["message"]["decision"] in ("ready","refused") and previous["message"]["decision"]!=decision:
                raise ValueError("本任务已有最终决定，更改名单需重新签发")
            updated={**self.states,site:doc}
            snapshot(self.path,updated)
            self.states=updated
        return msg

def transmit(kit,job,doc):
    ctx=tls(kit,False)
    with socket.create_connection((job["host"],job["receipt_port"]),timeout=3) as raw, ctx.wrap_socket(raw,server_hostname=SERVER) as sock:
        if digest(sock.getpeercert(binary_form=True))!=job["certificates"]["coordinator"]:
            raise ValueError("协调端身份不符")
        sock.sendall(wire(doc)+b"\n")
        with sock.makefile("rb") as f: reply=json.loads(f.readline(4096))
        if reply!=doc["message"]: raise ValueError("未收到对应确认")

def listen(raw,inbox):
    ctx=tls(inbox.folder/"coordinator",True)
    raw.listen(8)
    def loop():
        while True:
            try: conn,_=raw.accept()
            except OSError:return
            try:
                with closing(conn):
                    conn.settimeout(3)
                    with ctx.wrap_socket(conn,server_side=True) as sock,sock.makefile("rb") as f:
                        data=f.readline(8193)
                        if len(data)>8192:raise ValueError("回执过长")
                        msg=inbox.record(json.loads(data),digest(sock.getpeercert(binary_form=True)))
                        sock.sendall(wire(msg)+b"\n")
            except Exception:
                continue
    threading.Thread(target=loop,daemon=True,name="signed-site-receipts").start()

