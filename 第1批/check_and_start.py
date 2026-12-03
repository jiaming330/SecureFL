"""Check the native CKKS runtime before serving; optional two-round self-test."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def main():
    from preflight import run_checks
    if sys.argv[1:] == ["--preflight"]:
        report = run_checks()
        print(json.dumps(report, indent=2))
        return 0 if all(report["available"].values()) else 1
    if sys.argv[1:] == ["--verify"]:
        import serve
        server = serve.Console.__new__(serve.Console)
        server.readiness = run_checks()
        server.start_job(2, "ckks", "patterns")
        server.process.wait(timeout=180)
        status = server.status()
        if status["state"] != "done" or len(status["rounds"]) != 2:
            raise RuntimeError(f"Training failed. See {server.job / 'log.txt'}")
        digest = hashlib.sha256((server.job / "model_final.pt").read_bytes()).hexdigest()
        if digest != status["sha256"]:
            raise RuntimeError("Final model digest mismatch")
        print(json.dumps({k:status[k] for k in ("run","mode","counts","sha256","rounds")}))
        return 0
    return subprocess.call([sys.executable, "-B", str(ROOT / "serve.py")], cwd=ROOT)

if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"Startup failed using {sys.executable}: {exc}", file=sys.stderr)
        sys.exit(1)

