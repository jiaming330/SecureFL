"""Loopback acceptance for independent station identities, vaults and two-ended byte accounting."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import numpy as np
from cryptography import x509
from cryptography.hazmat.primitives import hashes


def read(path):
    return json.loads(path.read_bytes())


def verify_traffic(coordinator,site_folders):
    live=read(coordinator/"live.json")
    assert live["state"]=="finished"
    events=[json.loads(s) for s in (coordinator/"traffic.jsonl").read_text("utf8").splitlines()]
    checks={}
    for site,folder in site_folders.items():
        remote=read(folder/"traffic.json")
        local=live["sites"][site]["traffic"]
        peer_events=[json.loads(s) for s in (folder/"traffic.jsonl").read_text("utf8").splitlines()]
        for direction,other in (("tx","rx"),("rx","tx")):
            assert local["tcp_"+direction]==remote["tcp_"+other]>local["app_"+direction]>0
            frames=[(e["kind"],e["round"],e["frame_bytes"]) for e in events if e["site"]==site and e["direction"]==direction]
            assert frames==[(e["kind"],e["round"],e["frame_bytes"]) for e in peer_events if e["direction"]==other]
            assert sum(n for _,_,n in frames)==local["app_"+direction]==remote["app_"+other]
        assert live["sites"][site]["state"]=="finished" and local["handshake_s"]>0
        checks[site]=local
    return checks


def stop(child):
    if child.poll() is None:
        child.terminate()
    child.wait(20)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    root=args.out.resolve()
    root.mkdir(parents=True,exist_ok=False)
    board=Path(__file__).resolve().parent
    cmd=[sys.executable,"-u",str(board/"run_modes.py")]
    def run(*args,ok=True):
        proc=subprocess.run([*cmd,*map(str,args)],capture_output=True,timeout=45)
        if (proc.returncode==0)!=ok:
            raise RuntimeError(proc.stderr.decode(errors="replace"))
        return proc.stdout
    requests=root/"requests"
    requests.mkdir()
    sites=["site-1","site-2"]
    with np.load(board/"samples.npz",allow_pickle=False) as data:
        for i,name in enumerate(sites):
            folder=root/name
            folder.mkdir()
            run("enroll","--site",name,"--out",folder/"identity")
            shutil.copyfile(folder/"identity"/(name+".csr"),requests/(name+".csr"))
            src=folder/"input.npz"
            np.savez(src,images=data["images"][i::2],labels=data["labels"][i::2])
            run("seal-data","--data",src,"--out",folder/"vault")
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    issued=root/"issued"
    run("prepare","--requests",requests,"--host","127.0.0.1","--port",port,"--out",issued,
        "--dataset","fashion","--sites",2,"--rounds",2,"--shared-user-test")
    coordinator=issued/"coordinator"
    ca=x509.load_pem_x509_certificate((coordinator/"ca.pem").read_bytes()).fingerprint(hashes.SHA256()).hex()
    assert list(issued.rglob("key.pem"))==[coordinator/"key.pem"]
    for name in sites:
        folder=root/name
        run("activate","--identity",folder/"identity","--issued",issued/name,"--out",folder/"wrong-ca","--ca-sha256","0"*64,ok=False)
        run("activate","--identity",folder/"identity","--issued",issued/name,"--out",folder/"active","--ca-sha256",ca)
    run("activate","--identity",root/sites[0]/"identity","--issued",issued/sites[1],
        "--out",root/"mismatch","--ca-sha256",ca,ok=False)
    processes={}
    snapshots=[]
    start=time.monotonic()
    with ExitStack() as stack:
        for role in ["coordinator",*sites]:
            folder=coordinator if role=="coordinator" else root/role/"active"
            arguments=[] if role=="coordinator" else ["--vault",str(root/role/"vault")]
            log=stack.enter_context((folder/"test.log").open("wb"))
            proc=subprocess.Popen([*cmd,"role","--kit",str(folder),*arguments],stdout=log,stderr=subprocess.STDOUT)
            stack.callback(stop,proc)
            processes[role]=proc
            if role=="coordinator":
                while not (folder/"listener.json").exists():
                    if proc.poll() is not None or time.monotonic()-start>60:
                        raise RuntimeError("Coordinator startup failed")
                    time.sleep(.02)
        while any(p.poll() is None for p in processes.values()):
            snap=read(coordinator/"live.json")
            states={s:r["state"] for s,r in snap["sites"].items()}
            if not snapshots or snapshots[-1]!=states:
                snapshots.append(states)
            if time.monotonic()-start>120:
                raise TimeoutError("Role job timeout")
            time.sleep(.02)
        assert all(p.returncode==0 for p in processes.values())
    assert any("training" in row.values() for row in snapshots)
    traffic=verify_traffic(coordinator,{s:root/s/"active" for s in sites})
    import field_receipts
    from cryptography.exceptions import InvalidSignature
    files=[]
    for role in ["coordinator",*sites]:
        file=root/(role+"-receipt.json")
        field_receipts.export(coordinator if role=="coordinator" else root/role/"active",file)
        files.append(file)
    signed=field_receipts.audit(coordinator,files)
    assert signed["endpoint_bytes_match"] and all(signed["observed_loopback"].values())
    changed=read(files[-1])
    changed["payload"]["traffic"]["tcp_tx"]+=1
    bad=root/"changed-receipt.json"
    bad.write_text(json.dumps(changed),"utf8")
    try:
        field_receipts.audit(coordinator,[*files[:-1],bad])
    except InvalidSignature:
        pass
    else:
        raise AssertionError("Modified receipt was accepted")
    result=read(coordinator/"result.json")
    assert hashlib.sha256((coordinator/"model.pt").read_bytes()).hexdigest()==result["model_sha256"]
    assert not any(p.suffix in (".npz",".enc",".csr") for p in coordinator.iterdir())
    backend=read(root/sites[0]/"vault"/"vault.json")["backend"]
    strict=root/"strict"
    run("prepare","--requests",requests,"--host","127.0.0.1","--port",port,"--out",strict,
        "--dataset","fashion","--sites",2,"--rounds",1)
    strict_ca=x509.load_pem_x509_certificate((strict/"coordinator/ca.pem").read_bytes()).fingerprint(hashes.SHA256()).hex()
    run("activate","--identity",root/sites[0]/"identity","--issued",strict/sites[0],
        "--out",root/"strict-site","--ca-sha256",strict_ca)
    with (strict/"probe.log").open("wb") as log:
        p=subprocess.Popen([*cmd,"role","--kit",str(strict/"coordinator")],stdout=log,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+60
            while not (strict/"coordinator/listener.json").exists():
                if p.poll() is not None or time.monotonic()>deadline:
                    raise RuntimeError("Strict coordinator could not start")
                time.sleep(.03)
            run("role","--kit",root/"strict-site","--vault",root/sites[0]/"vault",ok=False)
            assert p.wait(30)!=0
        finally:
            stop(p)
    refused=read(strict/"coordinator/failure.json")
    assert refused["type"]=="PermissionError" and "separate station OS account" in refused["error"]
    assert not (strict/"coordinator/model.pt").exists()
    if os.name=="nt":
        for name in sites:
            folder=root/name/"vault"
            acl=subprocess.check_output(["icacls",str(folder)],encoding="utf8",errors="replace")
            (root/(name+"-acl.log")).write_text(acl,"utf8")
    receipt=dict(physical_hosts=1,identity="signed CSR; station-generated private key",sites=sites,
                 vault_backend=backend,wrong_ca_and_mismatched_identity_rejected=True,per_direction_exact=True,
                 strict_shared_account_refusal=refused,signed_receipts=signed,modified_receipt_rejected=True,
                 site_states_sampled=snapshots,endpoint_traffic=traffic,result=result)
    (root/"verification.json").write_text(json.dumps(receipt,indent=2),"utf8")
    print("Verified",root/"verification.json")


if __name__=="__main__":
    main()

