"""Exercise the operator's loopback HTTP entry point and verify its returned model."""
import hashlib
import json
import threading
import io
import csv
import subprocess
import sys
import zipfile
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from serve import Console, UI


def main():
    with Console(("127.0.0.1", 0), UI) as server:
        server.origin = f"http://127.0.0.1:{server.server_port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            def get(path):
                with urlopen(server.origin + path, timeout=5) as response:
                    return response.read()

            def start(mode):
                req = Request(server.origin + "/start/1/" + mode, method="POST",
                              headers={"Origin": server.origin, "X-Field": "start","X-Dataset":"patterns"})
                with urlopen(req, timeout=5) as response:
                    return response.status

            report = json.loads(get("/preflight"))
            print(json.dumps(report), flush=True)
            assert b"/board.js" in get("/") and b"/preflight" in get("/board.js") and json.loads(get("/status"))["state"] == "idle"
            # Exercise rejection deterministically, including on hosts with a working PQC library.
            original = server.readiness["available"]["pqc"]
            server.readiness["available"]["pqc"] = False
            try:
                start("pqc")
                raise AssertionError("unavailable mode accepted")
            except HTTPError as exc:
                assert exc.code == 503 and server.job is None
            finally:
                server.readiness["available"]["pqc"] = original
            mode = "pqc" if original else "ckks"
            assert start(mode) == 200
            server.process.wait(timeout=240)
            status = json.loads(get("/status"))
            assert status["state"] == "done", status
            model = get("/model_final.pt")
            downloaded = Path(__file__).resolve().parent / "verification" / "downloads" / status["run"]
            downloaded.mkdir(parents=True, exist_ok=False)
            (downloaded / "downloaded_model.pt").write_bytes(model)
            assert len(model) == status["model_bytes"]
            assert hashlib.sha256(model).hexdigest() == status["sha256"]
            assert len(status["rounds"]) == 1 and status["mode"] == mode
            assert status["rounds"][0]["verified"] == (3 if original else 0)
            print(json.dumps({"run": status["run"], "mode": mode, "verified_uploads":
                              status["rounds"][0]["verified"], "model_sha256": status["sha256"],
                              "model_bytes": len(model), "blocked_mode_http": 503}))
        finally:
            server.shutdown()
            thread.join()
    # A fresh interpreter has no access to the old Console object.
    with subprocess.Popen([sys.executable, "-B", str(Path(__file__).with_name("serve.py")), "--no-browser"],
                          stdout=subprocess.PIPE, text=True) as restarted:
        try:
            origin = restarted.stdout.readline().strip()
            assert origin.startswith("http://127.0.0.1:")
            with urlopen(origin + "/jobs", timeout=10) as response:
                rows = json.load(response)
            record = next(row for row in rows if row["run"] == status["run"])
            assert record["state"] == "done" and record["sha256"] == status["sha256"]
            prefix = origin + "/jobs/" + status["run"]
            with urlopen(prefix + "/report", timeout=10) as response:
                report_bytes = response.read()
                (downloaded / "downloaded_report.zip").write_bytes(report_bytes)
                with zipfile.ZipFile(io.BytesIO(report_bytes)) as report:
                    result = json.loads(report.read("result.json"))
                    table = list(csv.DictReader(report.read("rounds.csv").decode().splitlines()))
                    assert len(table) == 1 and int(table[0]["application_bytes"]) == result["rounds"][0]["bytes"]
                    assert json.loads(report.read("terminal.json"))["state"] == "done"
                    assert json.loads(report.read("request.json"))["run"] == status["run"]
            with urlopen(prefix + "/model", timeout=10) as response:
                assert hashlib.sha256(response.read()).hexdigest() == status["sha256"]
            print("Fresh service: archived job, receipt, CSV, result and model verified", flush=True)
        finally:
            restarted.terminate()
            restarted.wait(timeout=15)


if __name__ == "__main__":
    main()
