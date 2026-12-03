"""Export allowlisted, signed public evidence from each role and reconcile on one machine."""
import argparse
import base64
import json
from pathlib import Path
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec


def read(path):
    return json.loads(path.read_bytes())


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def export(folder, out):
    kit=read(folder/"kit.json")
    job,role=kit["job"],kit["role"]
    if role=="coordinator":
        data=read(folder/"result.json")
        live=read(folder/"live.json")
        if live["job"]!=job["id"] or live["state"]!="finished":
            raise ValueError("Coordinator has not finished this job")
        evidence=dict(traffic=data["traffic"],peer_loopback={s:live["sites"][s]["peer_loopback"] for s in job["sites"]},
                      model_sha256=data["model_sha256"])
    else:
        data=read(folder/"site_result.json")
        if data["site"]!=role or data["rounds"]!=job["rounds"]:
            raise ValueError("Site identity or rounds differ")
        evidence=dict(traffic=read(folder/"traffic.json"))
    if data["job"]!=job["id"]:
        raise ValueError("Evidence belongs to a different job")
    payload=dict(job=job["id"],role=role,rounds=job["rounds"],**evidence)
    fmt=serialization.Encoding.PEM
    cert=x509.load_pem_x509_certificate((folder/"cert.pem").read_bytes())
    key=serialization.load_pem_private_key((folder/"key.pem").read_bytes(),password=None)
    signature=key.sign(canonical(payload),ec.ECDSA(hashes.SHA256()))
    with out.open("x",encoding="utf8") as f:
        json.dump(dict(payload=payload,signature=base64.b64encode(signature).decode(),
                       certificate=cert.public_bytes(fmt).decode()),f,indent=2)


def audit(folder, files):
    kit=read(folder/"kit.json")
    if kit["role"]!="coordinator":
        raise ValueError("Use the independently retained coordinator kit")
    job=kit["job"]
    roles=["coordinator",*job["sites"]]
    ca=x509.load_pem_x509_certificate((folder/"ca.pem").read_bytes())
    receipts={}
    for path in files:
        row=read(path)
        p=row["payload"]
        role=p["role"]
        if role not in roles or role in receipts or p["job"]!=job["id"] or p["rounds"]!=job["rounds"]:
            raise ValueError("Wrong or duplicate receipt identity")
        cert=x509.load_pem_x509_certificate(row["certificate"].encode())
        cert.verify_directly_issued_by(ca)
        if cert.fingerprint(hashes.SHA256()).hex()!=job["certificates"][role]:
            raise ValueError("Certificate differs from job roster")
        cert.public_key().verify(base64.b64decode(row["signature"],validate=True),canonical(p),ec.ECDSA(hashes.SHA256()))
        receipts[role]=p
    if set(receipts)!=set(roles):
        raise ValueError("Missing role receipts")
    up=down=0
    for role in job["sites"]:
        server=receipts["coordinator"]["traffic"][role]
        client=receipts[role]["traffic"]
        for layer in ("tcp","app"):
            for left,right in (("tx","rx"),("rx","tx")):
                if not server[layer+"_"+left]==client[layer+"_"+right]>0:
                    raise ValueError("Endpoint counts differ for "+role)
        up+=server["tcp_rx"]
        down+=server["tcp_tx"]
    return dict(job=job["id"],signed_roles=roles,endpoint_bytes_match=True,tcp_payload_up=up,
                tcp_payload_down=down,observed_loopback=receipts["coordinator"]["peer_loopback"],
                shared_user_test=job.get("shared_user_test",False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="cmd",required=True)
    ex=sub.add_parser("export")
    ex.add_argument("--kit",type=Path,required=True)
    ex.add_argument("--out",type=Path,required=True)
    ck=sub.add_parser("audit")
    ck.add_argument("--kit",type=Path,required=True)
    ck.add_argument("receipts",nargs="+",type=Path)
    args=parser.parse_args()
    if args.cmd=="export":
        export(args.kit,args.out)
    else:
        print(json.dumps(audit(args.kit,args.receipts),indent=2))

