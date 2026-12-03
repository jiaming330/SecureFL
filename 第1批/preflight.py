"""Check a local demo installation. No remote peers or persistent keys required."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math
import subprocess
import sys
import shutil
import tempfile

ROOT = Path(__file__).resolve().parent
CHECKS = ("storage", "workload", "ckks", "pqc")
INPUT_HASHES = {
    "samples.npz": "1480b203c44693245de6cd97f23b845cf04be7a418bd1992d1776a0409cd819b",
    "config.json": "953b7dcceadaddb0699bad88325e3c7d5fdbe6f8fe7d86b0593a1ad47895fa15",
}


def probe(name):
    sys.path.insert(0, str(ROOT / "core"))
    if name == "storage":
        if shutil.disk_usage(ROOT).free < 512*1024**2:
            raise ValueError("disk space below 512 MiB")
        runs = ROOT / "runs"
        runs.mkdir(exist_ok=True)
        with tempfile.TemporaryFile(dir=runs) as handle:
            handle.write(b"write-probe")
            handle.flush()
        return
    if name == "workload":
        for filename, expected in INPUT_HASHES.items():
            if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != expected:
                raise ValueError(f"{filename} hash mismatch")
        import train_demo  # loads the same trainer, NumPy and Torch as the UI
        return
    if name == "ckks":
        import tenseal as ts
        params = json.loads((ROOT / "config.json").read_text("utf-8"))["ckks"]
        context = ts.context(ts.SCHEME_TYPE.CKKS, params["poly_modulus_degree"],
                             coeff_mod_bit_sizes=params["coeff_mod_bit_sizes"])
        context.global_scale = params["global_scale"]
        vector = ts.ckks_vector(context, [0.25])
        if not math.isclose((vector + vector).decrypt()[0], 0.5, rel_tol=0, abs_tol=1e-5):
            raise ValueError("CKKS arithmetic mismatch")
        return
    from crypto.pqc_identity_channel import PQCClient, PQCServer
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    server = PQCServer.create()
    client = PQCClient.create("local-test", trusted_server_signature_public_key=server.identity.public_key)
    server.register_client_identity(client.identity.identity_id, client.identity.public_key)
    reply, local = client.respond_to_offer(server.create_offer())
    peer = server.accept_response(reply, client_signature_public_key=client.identity.public_key)
    import secrets
    nonce = secrets.token_bytes(12)
    message = b"site-preflight"
    sealed = AESGCM(local.session_key).encrypt(nonce, message, b"local")
    if AESGCM(peer.session_key).decrypt(nonce, sealed, b"local") != message:
        raise ValueError("AEAD round trip mismatch")


def run_checks():
    results = {}
    for name in CHECKS:
        try:
            p = subprocess.run([sys.executable, "-B", __file__, "--probe", name], cwd=ROOT,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
            ok = p.returncode == 0 and p.stdout.strip().endswith(b"probe-ok")
            reason = "" if ok else f"probe exit {p.returncode}"
            if not ok:
                for line in p.stderr.decode("utf-8", errors="replace").splitlines():
                    if line.startswith("probe-error "):
                        reason = line[:240]
            results[name] = {"passed": ok, "detail": reason}
        except (subprocess.TimeoutExpired, OSError) as exc:
            results[name] = {"passed": False, "detail": type(exc).__name__}
    actions = {
        "storage": "将整个工作台解压到当前用户可写目录，并保留至少 512 MiB 空间；安装建议预留 4 GiB。",
        "workload": "使用安装环境启动；若 samples.npz/config.json 摘要不符，请从原包恢复这两个文件，保留已有 runs。",
        "ckks": "运行在线安装入口修复 TenSEAL/NumPy 环境；CKKS 不通过时两种训练模式均不可用。",
        "pqc": "修复 pqcrypto/cryptography 后重新启动；训练入口与 CKKS 通过时仍可使用 CKKS 模式。",
    }
    for name, check in results.items():
        check["action"] = "无需处理" if check["passed"] else actions[name]
        if "WinError 4551" in check["detail"]:
            check["action"] = "Windows 应用控制阻止了当前运行库。请使用本工作台已获准运行的 CPU 环境并重启，或联系设备管理员。"
    basic = all(results[name]["passed"] for name in ("storage", "workload", "ckks"))
    return {"scope": "local_demo", "checked_utc": datetime.now(timezone.utc).isoformat(),
            "python": sys.version.split()[0], "checks": results,
            "available": {"plain": results["storage"]["passed"] and results["workload"]["passed"], "ckks": basic, "pqc": basic and results["pqc"]["passed"]}}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--probe" and sys.argv[2] in CHECKS:
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002)
        try:
            probe(sys.argv[2])
        except Exception as exc:
            cause = exc
            while cause.__cause__ is not None:
                cause = cause.__cause__
            print(f"probe-error {type(cause).__name__}: {cause}", file=sys.stderr)
            sys.exit(1)
        print("probe-ok")
    else:
        report = run_checks()
        print(json.dumps(report, indent=2))
        sys.exit(0 if all(report["available"].values()) else 1)
