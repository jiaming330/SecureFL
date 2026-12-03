"""Run a controlled local pairing and a site-disconnect check on disposable jobs."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import time


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wait_for(check, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return
        time.sleep(.05)
    raise TimeoutError("Expected event did not arrive")


def stop_owned(child):
    if child.poll() is None:
        child.terminate()
    child.wait(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ef-reference", type=Path, help="Existing two-round, three-site Fashion sample POC")
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    cli = [sys.executable, "-u", str(args.board.resolve() / "run_modes.py")]
    for alg in ("full", "ef"):
        if alg == "ef" and args.ef_reference:
            continue
        with (root / (alg + ".log")).open("wb") as log:
            subprocess.run(cli + ["poc", "--dataset", "fashion", "--rounds", "2", "--sites", "3",
                                  "--algorithm", alg, "--out", str(root / alg)],
                           check=True, timeout=240, stdout=log, stderr=subprocess.STDOUT)
    full = root / "full"
    ef = args.ef_reference.resolve() if args.ef_reference else root / "ef"
    a, b = (read(p / "coordinator/kit.json")["job"] for p in (full, ef))
    for key in ("rounds", "sites", "dataset", "model", "classes"):
        assert a[key] == b[key], key
    assert a["algorithm"] == "full" and b["algorithm"] == "ef"
    inputs = {}
    for s in a["sites"]:
        assert digest(full / s / "demo.npz") == digest(ef / s / "demo.npz")
        inputs[s] = digest(full / s / "demo.npz")
    pair = {}
    for alg, p in (("full", full), ("ef", ef)):
        result = read(p / "result.json")
        assert len(result["rounds"]) == 2 and result["exit_codes"] == [0] * 4
        assert digest(p / "coordinator/model.pt") == result["model_sha256"]
        pair[alg] = result
    assert [s["train"] for s in pair["full"]["sites"]] == [s["train"] for s in pair["ef"]["sites"]]

    # Use only private loopback and process handles created by this test.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    drop = root / "disconnect"
    subprocess.run(cli + ["prepare", "--out", str(drop), "--host", "127.0.0.1",
                          "--port", str(port), "--rounds", "20", "--sites", "2",
                          "--dataset", "fashion", "--demo-shards"], check=True)
    procs = {}
    with ExitStack() as stack:
        for role in ("coordinator", "site-1", "site-2"):
            folder = drop / role
            log = stack.enter_context((folder / "process.log").open("wb"))
            proc = subprocess.Popen(cli + ["role", "--kit", str(folder)], stdout=log, stderr=subprocess.STDOUT)
            stack.callback(stop_owned, proc)
            procs[role] = proc
            if role == "coordinator":
                wait_for((folder / "listener.json").exists, 60)
        wait_for(lambda: b"Round 1 " in (drop / "coordinator/process.log").read_bytes(), 120)
        assert all(p.poll() is None for p in procs.values())
        procs["site-2"].terminate()
        exits = {role: p.wait(60) for role, p in procs.items()}
    failure = read(drop / "coordinator/failure.json")
    assert all(exits.values()) and not (drop / "coordinator/result.json").exists()
    assert not (drop / "coordinator/model.pt").exists()
    receipt = dict(physical_hosts=1, transport="loopback mTLS", matched_site_npz_sha256=inputs,
                   paired=pair, disconnected=dict(trigger="after round 1, terminate owned site-2",
                       exit_codes=exits, coordinator=failure, success_record=False, final_model=False))
    (root / "acceptance.json").write_text(json.dumps(receipt, indent=2), "utf8")
    print(json.dumps(receipt, ensure_ascii=True))


if __name__ == "__main__":
    main()
