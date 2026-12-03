"""Open independent local operator consoles for one coordinator and two demo sites."""
import os
from pathlib import Path
import subprocess
import sys
import time
import webbrowser
from urllib.request import urlopen
import json
import tempfile

root=Path(__file__).resolve().parent
store=Path(os.environ.get("LOCALAPPDATA",Path.home()))/"SecureFL-PQ-Org"/"rehearsal-contract-v1"
store.mkdir(parents=True,exist_ok=True)
for role in ("central","station-A","station-B"):
    endpoint=store/(role+".url")
    if endpoint.exists():
        address=endpoint.read_text().strip()
        if address.startswith("http://127.0.0.1:"):
            try:
                with urlopen(address+"/org/state",timeout=1) as r: state=json.load(r)
                if state["role"]==("central" if role=="central" else "site"):
                    webbrowser.open(address+"/org")
                    continue
            except (OSError,ValueError,KeyError): pass
    args=["serve.py","--no-browser"] if role=="central" else ["org_http.py","--no-browser","--root",str(store/role)]
    with tempfile.NamedTemporaryFile(dir=store,prefix=role,suffix=".log",delete=False) as log:
        child=subprocess.Popen([sys.executable,"-B","-u",*args],cwd=root,stdout=log,stderr=subprocess.STDOUT,
            env=dict(os.environ,SECUREFL_ORG_CENTRAL=str(store/"coordinator")),creationflags=subprocess.CREATE_NO_WINDOW)
    for _ in range(160):
        lines=Path(log.name).read_text(errors="replace").splitlines()
        urls=[line.split("/org")[0] for line in lines if line.startswith("http://127.0.0.1:")]
        if urls:
            endpoint.write_text(urls[0])
            webbrowser.open(urls[0]+"/org")
            break
        if child.poll() is not None:raise RuntimeError("启动失败，请查看 "+log.name)
        time.sleep(.25)
    else: raise TimeoutError("启动尚未确认，请查看 "+log.name)

