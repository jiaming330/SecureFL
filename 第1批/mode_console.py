"""Loopback dashboard for local role jobs. Provisioning keys stay outside HTTP responses."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

ROOT=Path(__file__).resolve().parent
STORE=ROOT/"role_runs"
IDS=re.compile(r"[0-9a-f]{32}")
DATASETS={"patterns","fashion_full","cifar10_full","mnist_full","kmnist_full"}


def active(console):
    p=getattr(console,"role_process",None)
    return p is not None and p.poll() is None


def launch(console,request):
    mode=request.get("mode")
    dataset=request.get("dataset")
    algorithm=request.get("algorithm")
    rounds=request.get("rounds")
    sites=request.get("sites")
    if (mode not in ("simulate","poc") or dataset not in DATASETS or algorithm not in ("full","ef","def","adaptive") or
            type(rounds) is not int or not 1<=rounds<=100 or type(sites) is not int or not 2<=sites<=8):
        raise ValueError("请选择有效的模式、数据集、算法、站点数和轮数。")
    if algorithm=="adaptive" and dataset not in ("fashion_full","cifar10_full"):
        raise ValueError("自适应预算需要 Fashion-MNIST 或 CIFAR-10 的公共验证集。")
    if not console.readiness["available"].get("ckks"):
        raise ValueError("CKKS 环境预检未通过，请查看工作台环境诊断。")
    if active(console) or (console.process and console.process.poll() is None):
        raise ValueError("已有本机作业运行中，请在结束后再启动。")
    STORE.mkdir(exist_ok=True)
    folder=STORE/uuid4().hex
    folder.mkdir()
    (folder/"request.json").write_text(json.dumps(request),"utf8")
    cmd=[sys.executable,"-u",str(ROOT/"run_modes.py"),mode,"--out",str(folder/"runtime"),
         "--dataset",dataset,"--algorithm",algorithm,"--sites",str(sites),"--rounds",str(rounds)]
    with (folder/"log.txt").open("wb") as log:
        console.role_process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,
                                              env=dict(os.environ,PYTHONIOENCODING="utf-8"))
    console.role_job=folder.name
    return folder.name


def jobs(console):
    rows=[]
    if not STORE.exists():
        return rows
    for folder in sorted(STORE.iterdir(),key=lambda x:x.stat().st_mtime,reverse=True):
        if not IDS.fullmatch(folder.name) or not (folder/"request.json").is_file():
            continue
        root=folder/"runtime"
        request=json.loads((folder/"request.json").read_bytes())
        log=root/"coordinator"/"process.log" if request["mode"]=="poc" else folder/"log.txt"
        details=json.loads((root/"result.json").read_bytes()) if (root/"result.json").is_file() else None
        running=getattr(console,"role_job",None)==folder.name and active(console)
        # A dashboard restart cannot determine ownership of an older attempt.
        state="完成" if details else "运行中" if running else "失败" if getattr(console,"role_job",None)==folder.name else "待核实"
        if details is None and ((root/"coordinator"/"failure.json").exists() or (root/"failure.json").exists()):
            state="失败"
        lines=log.read_text("utf8",errors="replace").splitlines() if log.is_file() else []
        error=""
        if state=="失败":
            for file in [*sorted(root.glob("*/failure.json")),root/"failure.json",folder/"log.txt"]:
                if file.exists():
                    if file.suffix==".json":
                        error=str(json.loads(file.read_bytes()).get("error",""))[:500]
                    else:
                        error=next(iter(file.read_text("utf8",errors="replace").strip().splitlines()[-1:]),"")[:500]
                    break
        live_path=root/"coordinator"/"live.json"
        live=json.loads(live_path.read_bytes()) if live_path.exists() else None
        rows.append(dict(id=folder.name,request=request,state=state,result=details,error=error,live=live,
                         completed=sum(s.startswith("Round ") for s in lines)))
    return rows


def model_file(run):
    if not IDS.fullmatch(run):
        raise ValueError("Invalid run")
    folder=STORE/run/"runtime"
    result=json.loads((folder/"result.json").read_bytes())
    path=folder/"coordinator"/"model.pt" if result["mode"]=="poc" else folder/"model.pt"
    from hashlib import sha256
    body=path.read_bytes()
    if sha256(body).hexdigest()!=result["model_sha256"]:
        raise ValueError("模型摘要与完成记录不一致")
    return body

