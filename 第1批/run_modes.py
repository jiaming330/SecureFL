"""SecureFL role runner. Use the same recipe locally, over loopback, or across authorized hosts."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_EXCEPTION
import contextlib
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from uuid import uuid4

from local_datasets import FULL_IDS, lookup
from site_transport import Channel, SERVER, digest, issue_kits, tls
from metered_tls import MeteredTLS
from role_observer import Observer
from site_vault import principal_tag

HERE=Path(__file__).resolve().parent
DATASETS=("patterns","fashion",*FULL_IDS)


def save(path,record):
    tmp=path.with_suffix(".writing")
    tmp.write_text(json.dumps(record,indent=2,allow_nan=False),"utf8")
    os.replace(tmp,path)


def recipe(args):
    item,src=lookup(args.dataset)
    parameters = {}
    if args.algorithm in ("adaptive", "def"):
        from experiment_options import apply, options
        from local_datasets import configure
        cfg = json.loads((HERE/"config.json").read_bytes())
        configure(cfg, item)
        apply(cfg, options(args.algorithm, "ckks", 20, args.dataset))
        if args.algorithm == "adaptive":
            parameters.update(public_budget=cfg["competition_public_budget"], public_dataset_sha256=item["sha256"])
        else:
            parameters.update(def_lambda=cfg["defa_fl"]["lambda"])
    return dict(id=uuid4().hex, protocol=3, **parameters, local_vault_required=bool(getattr(args,"requests",None)),
                shared_user_test=bool(getattr(args,"shared_user_test",False)),
                dataset=args.dataset, model=item.get("model","MLP"),
                classes=item["classes"], algorithm=args.algorithm, rounds=args.rounds,
                sites=[f"site-{i+1}" for i in range(args.sites)], host=args.host,port=args.port)


def shards(root,job):
    import numpy as np
    item,src=lookup(job["dataset"])
    if digest(src.read_bytes())!=item["sha256"]:
        raise ValueError("Public dataset digest mismatch")
    with np.load(src,allow_pickle=False) as f:
        x,y=f["images"],f["labels"]
    order=np.random.default_rng(42).permutation(len(y))
    for role,indices in zip(job["sites"],np.array_split(order,len(job["sites"]))):
        folder=root/role
        folder.mkdir(exist_ok=True)
        np.savez(folder/"demo.npz",images=x[indices],labels=y[indices])


class RemotePeer:
    def __init__(self,chan,hello):
        self.chan=chan
        self.site,self.pid,self.count=hello["site"],hello["pid"],hello["count"]
        if type(self.count) is not int or not 0<self.count<=100_000_000:
            raise ValueError("Invalid site sample count")

    def setup(self,public):
        self.chan.send("public",0,public)

    def update(self,model,rnd,total,packs=None):
        self.rnd=rnd
        self.chan.send("train",rnd,model,total=total,**({"packs":packs} if packs is not None else {}))
        self.chan.receive("training",rnd)
        self.chan.receive("upload",rnd)
        return self.chan.receive("update",rnd)[1]

    def decrypt(self,combined,rnd):
        self.chan.send("aggregate",rnd,combined.serialize())
        return self.chan.receive("delta",rnd)[1]

    def evaluate(self,model):
        self.chan.send("evaluate",self.rnd,model)
        return self.chan.receive("metrics",self.rnd)[0]


def collect_round(peers, model, rnd, total, packs):
    """One worker owns each TLS channel until all sites finish this round."""
    with ThreadPoolExecutor(max_workers=len(peers), thread_name_prefix="site") as pool:
        futures = [pool.submit(p.update, model, rnd, total, packs) for p in peers]
        done, _ = wait(futures, return_when=FIRST_EXCEPTION)
        for failed in done:
            if failed.exception() is not None:
                for peer, future in zip(peers, futures):
                    if not future.done():
                        with contextlib.suppress(OSError):
                            peer.chan.sock.raw.shutdown(socket.SHUT_RDWR)
                failed.result()
        return [future.result() for future in futures]


def coordinator(folder,job,observer):
    from site_learning import train
    ctx=tls(folder,True)
    peers={}
    with contextlib.ExitStack() as stack:
        listener=stack.enter_context(socket.create_server((job["host"],job["port"]),backlog=len(job["sites"])))
        listener.settimeout(300)
        save(folder/"listener.json",dict(port=listener.getsockname()[1],pid=os.getpid()))
        public=b""
        while len(peers)<len(job["sites"]):
            raw,address=listener.accept()
            raw.settimeout(900)
            with contextlib.ExitStack() as incoming:
                incoming.callback(raw.close)
                sock=MeteredTLS(raw,ctx,True)
                try:
                    sock.handshake()
                except (OSError,EOFError) as exc:
                    observer.record(dict(kind="handshake_failed",error=type(exc).__name__,
                                         traffic=dict(sock.counters)))
                    raise
                pin=digest(sock.getpeercert(binary_form=True))
                expected=next((s for s in job["sites"] if job["certificates"][s]==pin),None)
                if expected is None or expected in peers:
                    raise ValueError("Certificate is not an available member of this job")
                observer.connections[expected]=sock
                import ipaddress
                observer.data["sites"][expected]["peer_loopback"]=ipaddress.ip_address(address[0]).is_loopback
                chan=Channel(sock,job,observer,expected,folder,server=True)
                hello,body=chan.receive("hello",0)
                role=hello["site"]
                if job.get("local_vault_required") and not job.get("shared_user_test"):
                    account=hello.get("principal","")
                    if len(account)!=64 or account==principal_tag(job["id"]):
                        observer.stage(expected,"rejected",0)
                        raise PermissionError("Deployment requires a separate station OS account or host")
                if (role!=expected or
                    bool(body)!=(role==job["sites"][0])):
                    raise ValueError("Site identity or key-owner mismatch")
                observer.stage(role,"connected",0)
                peers[role]=RemotePeer(chan,hello)
                if body:
                    public=body
                stack.enter_context(incoming.pop_all())
        ordered=[peers[s] for s in job["sites"]]
        result=train(job,ordered,public,folder,"role-processes", collect_updates=collect_round)
        for peer in ordered:
            peer.chan.send("finish",job["rounds"])
            peer.chan.receive("finished",job["rounds"])
            peer.chan.sock.finish()
            observer.stage(peer.site,"finished",job["rounds"])
        result["traffic"]={p.site:dict(p.chan.sock.counters) for p in ordered}
        save(folder/"result.json",result)
        observer.end("finished")


def site(folder,job,role,data,port):
    from site_learning import Site, as_wire, codec, packed
    learner=Site(job,role,data)
    ctx=tls(folder,False)
    observer=Observer(folder,job,False)
    started=time.perf_counter()
    with socket.create_connection((job["host"],port or job["port"]),timeout=30) as raw:
        raw.settimeout(900)
        sock=MeteredTLS(raw,ctx,False)
        sock.counters["connect_s"]=time.perf_counter()-started
        try:
            sock.handshake()
            if digest(sock.getpeercert(binary_form=True))!=job["certificates"]["coordinator"]:
                raise ValueError("Coordinator identity mismatch")
            chan=Channel(sock,job,observer,role,folder)
            public=learner.owner.public_context_bytes() if learner.owner else b""
            fields={"principal":principal_tag(job["id"])} if job.get("local_vault_required") else {}
            chan.send("hello",0,public,site=role,count=learner.count,pid=os.getpid(),**fields)
            received=chan.receive("public",0)[1]
            if public and received!=public:
                raise ValueError("Coordinator advertised different context")
            learner.setup(received)
            for rnd in range(1,job["rounds"]+1):
                meta,model=chan.receive("train",rnd)
                chan.send("training",rnd)
                packs = meta.get("packs")
                update=learner.update(model,rnd,meta["total"],packs)
                with (folder/"local_steps.jsonl").open("a",encoding="utf8") as log:
                    start, end = learner.sgd_interval
                    log.write(json.dumps(dict(round=rnd, pid=os.getpid(), sgd_start_ns=start, sgd_end_ns=end))+"\n")
                chan.send("upload",rnd)
                chan.send("update",rnd,update)
                if learner.owner:
                    wire=chan.receive("aggregate",rnd)[1]
                    layout=codec(job,learner.state,rnd,packs)
                    length=layout.output_length if layout else len(learner.residual)
                    chan.send("delta",rnd,as_wire(learner.owner.decrypt(packed(wire,length))))
                _,model=chan.receive("evaluate",rnd)
                chan.send("metrics",rnd,**learner.evaluate(model))
            chan.receive("finish",job["rounds"])
            chan.send("finished",job["rounds"])
            sock.finish()
        finally:
            save(folder/"traffic.json",dict(sock.counters))
    save(folder/"site_result.json",dict(job=job["id"],site=role,pid=os.getpid(),rounds=job["rounds"]))


def run_role(args):
    folder=args.kit.resolve()
    kit=json.loads((folder/"kit.json").read_bytes())
    role,job=kit["role"],kit["job"]
    if job.get("protocol") not in (2,3) or job["algorithm"] not in ("full","ef","def","adaptive"):
        raise ValueError("Unsupported site protocol or algorithm")
    if job["algorithm"] in ("def","adaptive") and job["protocol"] < 3:
        raise ValueError("Algorithm requires protocol v3")
    if job["algorithm"] == "def" and job.get("def_lambda") != 0.3:
        raise ValueError("Unsupported DEF coefficient")
    if job["algorithm"] == "adaptive" and job["dataset"] not in ("fashion_full","cifar10_full"):
        raise ValueError("Adaptive budgets require a supported public validation dataset")
    if job["host"] not in ("127.0.0.1","localhost","::1") and (
            job.get("protocol") not in (2,3) or not job.get("local_vault_required") or job.get("shared_user_test")):
        raise ValueError("Remote deployment requires v2 independently enrolled sites and private vaults")
    with (folder/"attempt.json").open("x") as f:
        json.dump(dict(pid=os.getpid(),start=time.time()),f)
    observer=Observer(folder,job,True) if role=="coordinator" else None
    try:
        if role=="coordinator":
            if args.data or args.vault:
                raise ValueError("Coordinator accepts no training-data path")
            coordinator(folder,job,observer)
        else:
            if job.get("local_vault_required") and not args.vault:
                raise ValueError("Independently enrolled sites require --vault")
            if args.vault:
                from site_vault import open_data
                with open_data(args.vault) as local:
                    site(folder,job,role,local,args.port)
            else:
                site(folder,job,role,args.data or folder/"demo.npz",args.port)
    except Exception as e:
        if observer:
            observer.end("failed")
        save(folder/"failure.json",dict(type=type(e).__name__,error=str(e)))
        raise


def poc(root,job):
    logs=[]
    children=[]
    failed_roles=[]
    def start(role, extra=()):
        log=(root/role/"process.log").open("wb")
        logs.append(log)
        child=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),"role","--kit",str(root/role),*extra],
                               stdout=log,stderr=subprocess.STDOUT)
        children.append(child)
        return child
    try:
        server=start("coordinator")
        ready=root/"coordinator"/"listener.json"
        deadline=time.monotonic()+120
        while not ready.exists():
            if server.poll() is not None or time.monotonic()>deadline:
                raise RuntimeError("Coordinator startup failed; see process.log")
            time.sleep(.1)
        port=json.loads(ready.read_bytes())["port"]
        for role in job["sites"]:
            start(role,["--port",str(port)])
        while any(p.poll() is None for p in children):
            if any(p.returncode not in (None,0) for p in children):
                failed_roles=[r for r,p in zip(["coordinator",*job["sites"]],children) if p.poll() not in (None,0)]
                if server.poll() is None:
                    try:
                        server.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass
                raise RuntimeError("A role failed; see role-specific process.log")
            time.sleep(.2)
        if any(p.returncode!=0 for p in children):
            raise RuntimeError("Role failure")
        result=json.loads((root/"coordinator"/"result.json").read_bytes())
        result.update(mode="poc",exit_codes=[p.returncode for p in children])
        save(root/"result.json",result)
    except Exception as exc:
        save(root/"failure.json",dict(error=str(exc),failed_roles=failed_roles))
        raise
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
            child.wait()
        for log in logs:
            log.close()
        # If a worker had to be stopped before the coordinator persisted its terminal state,
        # close the snapshot after all owned writers have exited.
        live_path=root/"coordinator"/"live.json"
        if (root/"failure.json").exists() and live_path.is_file():
            live=json.loads(live_path.read_bytes())
            if live["state"]!="failed":
                live["state"]="failed"
                for role,entry in live["sites"].items():
                    if entry["state"]!="finished":
                        entry["state"]="disconnected" if role in failed_roles else "stopped"
                save(live_path,live)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    for mode in ("simulate","poc","prepare"):
        p=sub.add_parser(mode)
        p.add_argument("--out",required=True,type=Path,help="New private working directory")
        p.add_argument("--dataset",choices=DATASETS,default="patterns")
        p.add_argument("--algorithm",choices=("ef","full","def","adaptive"),default="ef")
        p.add_argument("--rounds",type=int,default=2)
        p.add_argument("--sites",type=int,default=3)
        if mode=="prepare":
            p.add_argument("--host",required=True,help="Coordinator address reachable from enrolled sites")
            p.add_argument("--port",type=int,default=18445)
            p.add_argument("--demo-shards",action="store_true",help="Include separate public demo NPZs")
            p.add_argument("--requests",type=Path,help="Directory containing signed site-1.csr, site-2.csr, ...")
            p.add_argument("--shared-user-test",action="store_true",help="Allow a loopback qualification under one OS account")
        else:
            p.set_defaults(host="127.0.0.1",port=0)
    r=sub.add_parser("role")
    r.add_argument("--kit",required=True,type=Path)
    inputs=r.add_mutually_exclusive_group()
    inputs.add_argument("--data",type=Path,help="Site-local public training NPZ")
    inputs.add_argument("--vault",type=Path,help="Private data under the station OS account")
    r.add_argument("--port",type=int,help=argparse.SUPPRESS)
    e=sub.add_parser("enroll")
    e.add_argument("--site",required=True)
    e.add_argument("--out",type=Path,required=True)
    k=sub.add_parser("activate")
    for flag in ("identity","issued","out"):
        k.add_argument("--"+flag,required=True,type=Path)
    k.add_argument("--ca-sha256",required=True)
    v=sub.add_parser("seal-data")
    v.add_argument("--data",required=True,type=Path)
    v.add_argument("--out",required=True,type=Path)
    a=parser.parse_args()
    if a.mode=="seal-data":
        from site_vault import seal
        return seal(a.data,a.out)
    if a.mode=="enroll":
        from site_enrollment import enroll
        return enroll(a.site,a.out)
    if a.mode=="activate":
        from site_enrollment import activate
        return activate(a.identity,a.issued,a.out,a.ca_sha256)
    if a.mode=="role":
        return run_role(a)
    if getattr(a,"shared_user_test",False) and (a.host!="127.0.0.1" or not a.requests):
        parser.error("--shared-user-test is restricted to CSR qualification on 127.0.0.1")
    if a.mode=="prepare" and a.host not in ("127.0.0.1","localhost","::1") and not a.requests:
        parser.error("Provision remote sites with --requests from their own enrollment")
    if not 2<=a.sites<=8 or not 1<=a.rounds<=100 or (a.mode=="prepare" and not 1<=a.port<=65535):
        parser.error("Expected 2–8 sites, 1–100 rounds, and a valid deployment port")
    job=recipe(a)
    root=a.out.resolve()
    root.mkdir(parents=True,exist_ok=False,mode=0o700)
    if a.mode=="simulate":
        from site_learning import LocalPeer, train
        shards(root,job)
        sites=[LocalPeer(job,s,root/s/"demo.npz") for s in job["sites"]]
        result=train(job,sites,sites[0].owner.public_context_bytes(),root,"simulate")
        save(root/"result.json",result)
    else:
        issue_kits(root,job,getattr(a,"requests",None))
        if a.mode=="poc" or a.demo_shards:
            shards(root,job)
        if a.mode=="poc":
            poc(root,job)
    print(root,flush=True)


if __name__=="__main__":
    main()

