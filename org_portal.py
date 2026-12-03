"""Local, role-specific operator consoles wrapping the existing SecureFL runner."""
import argparse
import base64
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import socket
import participation as votes
import pq_station as pq
import sys
import tempfile
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from run_modes import recipe, save
from site_enrollment import activate, enroll, requested_keys, common_name
from site_transport import issue_kits
from site_vault import private_dir, seal

ROOT = Path(__file__).resolve().parent
ROLE = re.compile("site-[1-8]")
UID = re.compile("[0-9a-f]{32}")
PUBLIC = ("kit.json","ca.pem","cert.pem")
def read(path):
    return json.loads(path.read_bytes())

def fingerprint(cert):
    return cert.fingerprint(hashes.SHA256()).hex()

def canonical(doc):
    return json.dumps(doc,sort_keys=True,separators=(",",":")).encode()

def import_data(source, job, target):
    import numpy as np
    rgb = job["model"]=="CIFAR_SMALL_CNN"
    expected=(32,32,3) if rgb else (28,28)
    with zipfile.ZipFile(source) as archive:
        if sorted(archive.namelist())!=["images.npy","labels.npy"] or sum(x.file_size for x in archive.infolist())>300_000_000:
            raise ValueError("请选择只含 images、labels 的站点 NPZ，解压上限 300 MB")
        for name in archive.namelist():
            with archive.open(name) as f:
                version=np.lib.format.read_magic(f)
                if version!=(1,0):
                    raise ValueError("需要 NPY 1.0")
                shape,_,dtype=np.lib.format.read_array_header_1_0(f)
                if not shape or not 10<=shape[0]<=100000 or (name=="images.npy" and (shape[1:]!=expected or dtype!=np.uint8)) or (name=="labels.npy" and (len(shape)!=1 or dtype.kind not in "iu")):
                    raise ValueError("数据形状或类型与任务不符")
    with np.load(source,allow_pickle=False) as data:
        y=data["labels"]
        if len(y)!=len(data["images"]) or y.min()<0 or y.max()>=job["classes"]:
            raise ValueError("样本数或标签超出任务范围")
        count=len(y)
    seal(source,target)
    return count

def predict(job, model_path, image_path, pin):
    import numpy as np
    import torch
    from PIL import Image
    from site_learning import build_model,normalize_images
    if model_path.stat().st_size>32_000_000 or image_path.stat().st_size>12_000_000: raise ValueError("文件过大")
    raw=model_path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=pin.strip().lower(): raise ValueError("模型与中央端提供的 SHA-256 不符")
    checkpoint=torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
    if (checkpoint["model"],checkpoint["classes"])!=(job["model"],job["classes"]):raise ValueError("模型与任务不符")
    model=build_model(job["model"],job["classes"]).eval()
    model.load_state_dict(checkpoint["global_state"])
    rgb=job["model"]=="CIFAR_SMALL_CNN"
    with Image.open(image_path) as im:
        if im.width*im.height>12000000:raise ValueError("图片分辨率过大")
        x=np.array(im.convert("RGB" if rgb else "L").resize((32,32) if rgb else (28,28)))[None]
    with torch.inference_mode(): scores=model(normalize_images(job,x)).softmax(1)[0]
    if not torch.isfinite(scores).all(): raise ValueError("模型输出异常")
    k=int(scores.argmax())
    names={"fashion_full":"T恤 长裤 套衫 连衣裙 外套 凉鞋 衬衫 运动鞋 包 短靴".split(),"cifar10_full":"飞机 汽车 鸟 猫 鹿 狗 青蛙 马 船 卡车".split()}
    return dict(label=names[job["dataset"]][k] if job["dataset"] in names else str(k),score=round(float(scores[k]),5))

class Portal:
    def __init__(self, root, role):
        self.root,self.role=root,role
        if not root.exists():
            private_dir(root)
        self.statefile=root/"portal.json"
        self.state=read(self.statefile) if self.statefile.exists() else dict(sites={},jobs={})
        self.processes={}
        self.inboxes={}
        self.listeners={}
        if role=="central":
            for j,row in self.state["jobs"].items():
                if row.get("contract") and row["state"]=="待启动":
                    self.restore_inbox(j)

    def restore_inbox(self,j):
        d=self.jobdir(j)
        job=read(d/"coordinator/kit.json")["job"]
        self.inboxes[j]=votes.Inbox(d,job)
        try:
            sock=socket.create_server((job["host"],job["receipt_port"]))
        except OSError:
            return
        self.listeners[j]=sock
        votes.listen(sock,self.inboxes[j])

    def notify_site(self,j,decision):
        row=self.state["jobs"][j]
        kit=self.jobdir(j)/"active"
        doc=votes.signed(kit,decision)
        row.update(receipt=doc,ack=False)
        self.commit()
        try: votes.transmit(kit,read(kit/"kit.json")["job"],doc)
        except (OSError,ValueError): return
        row["ack"]=True

    def commit(self):
        save(self.statefile,self.state)

    def jobdir(self,j):
        if j not in self.state["jobs"] or not UID.fullmatch(j):
            raise ValueError("未知任务")
        return self.root/j

    def status(self):
        jobs=[]
        for j,row in reversed(list(self.state["jobs"].items())):
            d=self.jobdir(j)
            kit=d/("coordinator" if self.role=="central" else "active")
            live=read(kit/"live.json") if (kit/"live.json").exists() else {}
            result=read(kit/"result.json") if (kit/"result.json").exists() else {}
            state=row["state"]
            if (kit/"failure.json").exists(): state="执行失败"
            elif result or (kit/"site_result.json").exists(): state="完成"
            elif j in self.processes:
                state="运行中" if self.processes[j].poll() is None else "已退出，请查日志"
            elif (kit/"attempt.json").exists() or state=="启动中": state="需核对进程"
            extra={}
            if self.role=="central" and row.get("contract"):
                receipts=self.inboxes[j].states if j in self.inboxes else read(d/"participation.json") if (d/"participation.json").exists() else {}
                extra["votes"]={s:r["message"]["decision"] for s,r in receipts.items()}
            rounds=result.get("rounds",[])
            acc=rounds[-1]["correct"]/rounds[-1]["validation"] if rounds else None
            jobs.append(dict(row,id=j,state=state,live=live,rounds_done=len(rounds),accuracy=acc,model=result.get("model_sha256"),**extra))
        return dict(role=self.role,sites=self.state["sites"],jobs=jobs)

    def action(self,op,a):
        if self.role=="central":
            if op=="register":
                site=a["site"]
                if not ROLE.fullmatch(site) or site in self.state["sites"]: raise ValueError("编号无效或已登记")
                name=str(a["name"]).strip()
                if not 1<=len(name)<=60: raise ValueError("请填写机构名称")
                with tempfile.TemporaryDirectory(dir=self.root) as t:
                    p=Path(t)/(site+".csr")
                    p.write_bytes(a["csr"].encode("ascii"))
                    requested_keys(Path(t),[site])
                    pq.public(x509.load_pem_x509_csr(p.read_bytes()))
                    digest=hashlib.sha256(p.read_bytes()).hexdigest()
                    shutil.copyfile(p,self.root/(site+".csr"))
                self.state["sites"][site]=dict(name=name,digest=digest,approved=False)
            elif op=="approve":
                row=self.state["sites"][a["site"]]
                if a["pin"].strip().lower()!=row["digest"]: raise ValueError("与站点独立提供的 CSR 指纹不一致")
                row["approved"]=True
            elif op=="create":
                sites=sorted(set(a["sites"]))
                if not 2<=len(sites)<=8 or not all(self.state["sites"][s]["approved"] for s in sites):
                    raise ValueError("请选择至少两个已审核机构")
                if a["dataset"] not in ("patterns","fashion_full","cifar10_full","mnist_full","kmnist_full") or a["algorithm"] not in ("full","ef","def","adaptive"): raise ValueError("配置无效")
                if not re.fullmatch(r"[a-zA-Z0-9.:-]{1,253}",a["host"]) or not 1<=a["port"]<=65535 or not 1<=a["rounds"]<=100: raise ValueError("地址、端口或轮数无效")
                name=a["name"].strip()
                if not 1<=len(name)<=80: raise ValueError("请填写任务名称")
                args=SimpleNamespace(**{**a,"sites":len(sites),"requests":True})
                job=recipe(args)
                if a.get("rehearsal") is True:
                    if job["host"]!="127.0.0.1": raise ValueError("同机演练仅限 127.0.0.1")
                    job["shared_user_test"]=True
                job.update(sites=sites,title=name,application_profile=pq.PROFILE)
                job["data_contract"]=votes.contract(job)
                sock=socket.create_server((job["host"],0))
                job["receipt_port"]=sock.getsockname()[1]
                d=self.root/job["id"]
                d.mkdir()
                with tempfile.TemporaryDirectory(dir=d) as t:
                    for s in sites: shutil.copyfile(self.root/(s+".csr"),Path(t)/(s+".csr"))
                    issue_kits(d,job,Path(t))
                ca=x509.load_pem_x509_certificate((d/"coordinator/ca.pem").read_bytes())
                self.state["jobs"][job["id"]]=dict(name=name,sites=sites,rounds=job["rounds"],dataset=a["dataset"],algorithm=a["algorithm"],state="待启动",pin=fingerprint(ca),rehearsal=job["shared_user_test"],expires=ca.not_valid_after_utc.isoformat())
                self.state["jobs"][job["id"]].update(contract=job["data_contract"],receipt_port=job["receipt_port"])
                self.inboxes[job["id"]]=votes.Inbox(d,job)
                self.listeners[job["id"]]=sock
                votes.listen(sock,self.inboxes[job["id"]])
            elif op=="import_receipt":
                self.inboxes[a["id"]].record(a["bundle"])
            elif op=="start": self.start(a["id"])
            else: raise ValueError("中央端不支持此操作")
        elif op=="enroll":
            s=a["site"]
            if not ROLE.fullmatch(s) or self.state["sites"]: raise ValueError("编号无效或已有身份")
            enroll(s,self.root/"identity")
            csr=(self.root/"identity"/(s+".csr")).read_bytes()
            self.state["sites"][s]=dict(digest=hashlib.sha256(csr).hexdigest())
        elif op=="receive":
            bundle=a["bundle"]
            content=bundle["content"]
            ca=x509.load_pem_x509_certificate(content["ca.pem"].encode())
            if fingerprint(ca)!=a["pin"].strip().lower(): raise ValueError("CA 指纹不符")
            coordinator=x509.load_pem_x509_certificate(content["coordinator.pem"].encode())
            coordinator.verify_directly_issued_by(ca)
            if pq.public(ca)!=pq.public(coordinator):raise ValueError("协调端 ML-DSA 身份与核对的 CA 指纹不匹配")
            pq.verify(pq.public(ca),b"/invite",canonical(content),bundle["pq_signature"])
            if coordinator.subject!=common_name("coordinator"): raise ValueError("协调端证书身份不符")
            coordinator.public_key().verify(base64.b64decode(bundle["signature"]),canonical(content),ec.ECDSA(hashes.SHA256()))
            kit=json.loads(content["kit.json"])
            job=kit["job"]; j=job["id"]
            if job.get("application_profile")!=pq.PROFILE:raise ValueError("本版任务必须启用后量子应用通道")
            issued_leaf=x509.load_pem_x509_certificate(content["cert.pem"].encode())
            own_csr=x509.load_pem_x509_csr((self.root/"identity"/(next(iter(self.state["sites"]))+".csr")).read_bytes())
            if pq.public(issued_leaf)!=pq.public(own_csr):raise ValueError("邀请中的 ML-DSA 公钥与本站登记不符")
            if job.get("data_contract")!=votes.contract(job) or not 1<=job.get("receipt_port",0)<=65535:
                raise ValueError("请使用本版重新签发含数据合同的邀请")
            if not UID.fullmatch(j) or kit["role"] not in self.state["sites"] or j in self.state["jobs"] or job["certificates"]["coordinator"]!=fingerprint(coordinator): raise ValueError("任务或接收站点身份不符")
            d=self.root/j
            d.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=d) as t:
                for f in PUBLIC: (Path(t)/f).write_text(content[f],"ascii")
                activate(self.root/"identity",Path(t),d/"active",fingerprint(ca))
            self.state["jobs"][j]=dict(name=job["title"],sites=job["sites"],rounds=job["rounds"],dataset=job["dataset"],algorithm=job["algorithm"],state="待检查数据",rehearsal=job["shared_user_test"])
            self.state["jobs"][j]["contract"]=job["data_contract"]
            self.notify_site(j,"received")
        elif op=="sample":
            import numpy as np
            from local_datasets import lookup
            j=a["id"]; d=self.jobdir(j); row=self.state["jobs"][j]
            if not row.get("rehearsal") or row["state"] not in ("待检查数据","待确认"): raise ValueError("仅供同机演练")
            kit=read(d/"active/kit.json")
            job=kit["job"]
            info,path=lookup(job["dataset"])
            if hashlib.sha256(path.read_bytes()).hexdigest()!=info["sha256"]: raise ValueError("公开数据文件摘要不符")
            with np.load(path,allow_pickle=False) as f, tempfile.TemporaryDirectory(dir=d) as t:
                y=f["labels"]
                ix=np.array_split(np.random.default_rng(42).permutation(len(y)),len(job["sites"]))[job["sites"].index(kit["role"])]
                p=Path(t)/"local.npz"
                np.savez(p,images=f["images"][ix],labels=y[ix])
                target="vault-"+uuid4().hex
                count=import_data(p,job,d/target)
            row.update(state="待确认",samples=count,vault=target)
        elif op=="data":
            from tkinter import Tk,filedialog
            j=a["id"]; d=self.jobdir(j); row=self.state["jobs"][j]
            if row["state"] not in ("待检查数据","待确认"): raise ValueError("当前任务不能导入数据")
            w=Tk(); w.withdraw(); w.attributes("-topmost",True)
            try: path=filedialog.askopenfilename(parent=w,title="选择本站点 NPZ 数据",filetypes=[("NumPy 数据","*.npz")])
            finally: w.destroy()
            if not path: return
            with tempfile.TemporaryDirectory(dir=d) as t:
                snapshot=Path(t)/"local.npz"
                if Path(path).stat().st_size>300_000_000: raise ValueError("数据超出上限")
                shutil.copyfile(path,snapshot)
                target="vault-"+uuid4().hex
                count=import_data(snapshot,read(d/"active/kit.json")["job"],d/target)
            row.update(state="待确认",samples=count,vault=target)
        elif op=="predict":
            from tkinter import Tk,filedialog
            j=a["id"]; d=self.jobdir(j)
            if not (d/"active/site_result.json").is_file(): raise ValueError("请先完成本站训练")
            w=Tk(); w.withdraw(); w.attributes("-topmost",True)
            try:
                model=filedialog.askopenfilename(parent=w,title="选择中央端交付的模型",filetypes=[("模型","*.pt")])
                if not model:return
                image=filedialog.askopenfilename(parent=w,title="选择一张分类图片",filetypes=[("图片","*.png *.jpg *.jpeg")])
                if not image:return
            finally: w.destroy()
            self.state["jobs"][j]["prediction"]=predict(read(d/"active/kit.json")["job"],Path(model),Path(image),a["pin"])
        elif op=="accept": self.start(a["id"])
        elif op=="ready":
            j=a["id"]; row=self.state["jobs"][j]
            if row["state"]!="待确认" or a.get("confirmed") is not True or not row.get("contract"):
                raise ValueError("请先完成数据检查并核对标签合同")
            row["state"]="已同意参与"
            self.notify_site(j,"ready")
        elif op=="resend":
            j=a["id"]
            self.notify_site(j,self.state["jobs"][j]["receipt"]["message"]["decision"])
        elif op=="reject":
            row=self.state["jobs"][a["id"]]
            if row["state"] not in ("待检查数据","待确认"): raise ValueError("任务状态已改变")
            row["state"]="本站已拒绝"
            self.notify_site(a["id"],"refused")
        else: raise ValueError("站点端不支持此操作")
        self.commit()

    def start(self,j):
        d=self.jobdir(j); row=self.state["jobs"][j]
        central=self.role=="central"
        kit=d/("coordinator" if central else "active")
        if row["state"]!=("待启动" if central else "已同意参与") or (kit/"attempt.json").exists(): raise ValueError("任务已启动或准备未完成")
        if central and (j not in self.inboxes or any(self.inboxes[j].states.get(s,{}).get("message",{}).get("decision")!="ready" for s in row["sites"])):
            raise ValueError("须收齐原名单全部已签名就绪回执，拒绝参与须另建任务")
        args=[sys.executable,"-u",str(ROOT/"run_modes.py"),"role","--kit",str(kit)]
        if not central: args.extend(["--vault",str(d/row["vault"])])
        with (kit/"process.log").open("xb") as log:
            self.processes[j]=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT)
        row["state"]="启动中"
        if central and j in self.listeners: self.listeners.pop(j).close()

    def download(self,parts):
        if self.role=="site" and len(parts)==2 and parts[0]=="receipt":
            row=self.state["jobs"][parts[1]]
            return "participation-"+parts[1]+".json",json.dumps(row["receipt"]).encode()
        if self.role=="site" and parts==["csr"]:
            s=next(iter(self.state["sites"]))
            return s+".csr",(self.root/"identity"/(s+".csr")).read_bytes()
        if self.role!="central": raise ValueError("不支持")
        j=parts[1]; d=self.jobdir(j); center=d/"coordinator"
        if parts[0]=="model":
            data=(center/"model.pt").read_bytes()
            if hashlib.sha256(data).hexdigest()!=read(center/"result.json")["model_sha256"]: raise ValueError("摘要不符")
            return j+".pt",data
        if parts[0]!="invite" or len(parts)!=3 or parts[2] not in self.state["jobs"][j]["sites"]: raise ValueError("无此邀请")
        content={f:(d/parts[2]/f).read_text("ascii") for f in PUBLIC}
        content["coordinator.pem"]=(center/"cert.pem").read_text("ascii")
        key=serialization.load_pem_private_key((center/"key.pem").read_bytes(),None)
        sig=key.sign(canonical(content),ec.ECDSA(hashes.SHA256()))
        return parts[2]+"-invite.json",json.dumps(dict(content=content,signature=base64.b64encode(sig).decode(),
            pq_signature=pq.signed(center,b"/invite",canonical(content)))).encode()

