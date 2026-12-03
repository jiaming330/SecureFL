"""Serve a loopback-only training console; one fixed, finite job at a time."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from uuid import uuid4
import json
import os
import subprocess
import sys
import webbrowser
import hashlib
import mode_console
from preflight import run_checks
from experiment_options import options
from compare_runs import compare
from local_datasets import lookup, catalog, register, LIMIT, configure
from board_observations import observations
from urllib.parse import unquote
from workspace import RUNS, RUN_ID, MAX_ROUNDS, validate_rounds, inspect_run, export_result, utc_now, write_record, read_record

ROOT=Path(__file__).resolve().parent
class Console(HTTPServer):
    process=None
    job=None

    def __init__(self, *args, **kwargs):
        self.readiness = run_checks()
        super().__init__(*args, **kwargs)

    def start_job(self, rounds, mode, dataset_id="fashion_full", retry=None, algorithm="def", percent=20):
        validate_rounds(rounds)
        exp=options(algorithm,mode,percent,dataset_id)
        if not self.readiness['available'].get(mode, False):
            raise ValueError("Selected mode failed local preflight")
        selection, source=lookup(dataset_id)
        if hashlib.sha256(source.read_bytes()).hexdigest()!=selection["sha256"]:
            raise ValueError("所选数据集摘要不一致。")
        preset=json.loads((ROOT/'config.json').read_bytes())
        configure(preset,selection)
        if retry and (retry.get("preset") != preset or retry.get("samples_sha256") != selection["sha256"]):
            raise ValueError("原任务的配置或数据摘要已更改，请新建作业。")
        self.job=ROOT/'runs'/uuid4().hex
        self.job.mkdir(parents=True)
        self.process=None
        write_record(self.job/'request.json', dict(run=self.job.name, mode=mode,
            experiment=exp, rounds=rounds, created_utc=utc_now(), preset=preset, dataset=selection,
            samples_sha256=selection["sha256"],
            preflight=self.readiness, retry_of=retry["run"] if retry else None))
        env=dict(os.environ, PYTHONHASHSEED='42', CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='1',
                 MKL_NUM_THREADS='1', NVIDIA_TF32_OVERRIDE='0', TORCH_ALLOW_TF32_CUBLAS_OVERRIDE='0', PYTHONIOENCODING='utf-8')
        try:
            with (self.job/'log.txt').open('wb') as log:
                self.process=subprocess.Popen([sys.executable,'-B','-u',str(ROOT/'run_worker.py'),str(self.job)],
                                              env=env,stdout=log,stderr=subprocess.STDOUT)
        except OSError as exc:
            write_record(self.job/'terminal.json', dict(run=self.job.name, state="failed",
                         ended_utc=utc_now(), reason=type(exc).__name__))
            raise

    def run_history(self):
        if not RUNS.exists():
            return []
        jobs = [p for p in RUNS.iterdir() if RUN_ID.fullmatch(p.name) and p.is_dir() and p.resolve().parent==RUNS.resolve()]
        rows = [inspect_run(p, p==self.job and self.process is not None and self.process.poll() is None)
                for p in jobs]
        return sorted(rows, key=lambda row: (row['created_utc'] or '', row['run']), reverse=True)

    def status(self):
        if self.job is None: return dict(state='idle')
        code=self.process.poll() if self.process else -1
        path=self.job/'log.txt'
        log=path.read_text(encoding='utf8',errors='replace').splitlines() if path.exists() else []
        rounds=[line for line in log if line.startswith('Round ')]
        if code is None:
            request=json.loads((self.job/'request.json').read_bytes())
            return dict(state='running',run=self.job.name,log=rounds,
                        completed_rounds=len(rounds),target_rounds=request['rounds'])
        row=inspect_run(self.job)
        if code or row["state"]!="done":
            return dict(state='failed',run=self.job.name,reason=row.get("reason","请查看任务日志。"),exit_code=code)
        return dict(state='done',log=rounds,**json.loads((self.job/'result.json').read_text()))

class UI(BaseHTTPRequestHandler):
    def respond(self,body,mime,filename=None,status=200):
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        if filename:
            self.send_header('Content-Disposition', f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/org' or self.path.startswith('/org/'):
            from org_http import dispatch
            return dispatch(self, False)
        if self.path in ('/modes','/mode-guide'):
            file,kind=('modes.html','text/html') if self.path=='/modes' else ('运行方式与部署.md','text/plain')
            return self.respond((ROOT/file).read_bytes(),kind+';charset=utf-8')
        if self.path=='/role-jobs':
            return self.respond(json.dumps(mode_console.jobs(self.server)).encode(),'application/json')
        if self.path=='/station-monitor.js':
            return self.respond((ROOT/'station-monitor.js').read_bytes(),'text/javascript;charset=utf-8')
        if self.path=='/watched-site-job':
            folder=getattr(self.server,'watch_kit',None)
            live=folder/'live.json' if folder else None
            value=json.loads(live.read_bytes()) if live and live.is_file() else None
            return self.respond(json.dumps(value).encode(),'application/json')
        if self.path.startswith('/role-model/'):
            try:
                body=mode_console.model_file(self.path.split('/')[-1])
            except (ValueError,OSError,KeyError):
                return self.send_error(404)
            return self.respond(body,'application/octet-stream','securefl-role-model.pt')
        assets={'/lab.js':'text/javascript;charset=utf-8','/component_views.js':'text/javascript;charset=utf-8','/board.js':'text/javascript;charset=utf-8','/board.css':'text/css;charset=utf-8',
                '/archive.json':'application/json'}
        if self.path in assets:
            return self.respond((ROOT/self.path[1:]).read_bytes(),assets[self.path])
        if self.path=='/datasets':
            return self.respond(json.dumps(catalog()).encode(),'application/json')
        if self.path=='/jobs':
            return self.respond(json.dumps(self.server.run_history()).encode(),'application/json')
        parts=self.path.strip('/').split('/')
        if len(parts)==3 and parts[0]=='jobs' and RUN_ID.fullmatch(parts[1]) and parts[2]=='detail':
            job=RUNS/parts[1]
            if not job.is_dir() or job.resolve().parent!=RUNS.resolve():
                return self.send_error(404)
            active=job==self.server.job and self.server.process is not None and self.server.process.poll() is None
            summary=inspect_run(job,active)
            details=dict(summary=summary,request={},result={},terminal={},log=[])
            for key,filename in [('request','request.json'),('terminal','terminal.json')]:
                if (job/filename).exists():
                    try:
                        details[key]=read_record(job,filename)
                    except (ValueError,OSError):
                        pass
            if summary['state']=='done':
                details['result']=read_record(job,'result.json')
            log=job/'log.txt'
            if log.is_file() and log.resolve().parent==job.resolve():
                details['log']=[line for line in log.read_text('utf8',errors='replace').splitlines() if line.startswith('Round ')]
            details.update(observations(job))
            return self.respond(json.dumps(details).encode(),'application/json')
        if len(parts)==3 and parts[0]=='compare':
            try:
                report=compare(RUNS, parts[1], parts[2])
            except (KeyError, TypeError, OSError, ValueError) as exc:
                message=str(exc) if isinstance(exc, ValueError) else '任务证据不完整。'
                return self.respond(json.dumps({"error":message}).encode(),'application/json',status=409)
            return self.respond(json.dumps(report,allow_nan=False).encode(),'application/json')
        if self.path=='/compare.html':
            return self.respond((ROOT/'index.html').read_bytes(),'text/html;charset=utf-8')
        if len(parts)==3 and parts[0]=='jobs' and RUN_ID.fullmatch(parts[1]) and parts[2] in ('model','report'):
            job=RUNS/parts[1]
            if not job.is_dir() or job.resolve().parent!=RUNS.resolve():
                return self.send_error(404)
            if inspect_run(job)['state']!='done':
                return self.send_error(409, 'Run has no verified result')
            try:
                content=export_result(job,parts[2])
            except (ValueError, OSError, TypeError, KeyError):
                return self.send_error(409, 'Run changed during verification')
            model=parts[2]=='model'
            return self.respond(content,'application/octet-stream' if model else 'application/zip',
                                job.name+('_model.pt' if model else '_report.zip'))
        if self.path in ('/','/index.html','/history.html'):
            page=ROOT/'index.html'
            return self.respond(page.read_bytes(),'text/html;charset=utf-8')
        if self.path=='/status':
            return self.respond(json.dumps(self.server.status()).encode(),'application/json')
        if self.path=='/preflight':
            return self.respond(json.dumps(self.server.readiness).encode(),'application/json')
        if self.path=='/model_final.pt' and self.server.status()['state']=='done':
            return self.respond((self.server.job/'model_final.pt').read_bytes(),'application/octet-stream')
        self.send_error(404)

    def do_POST(self):
        if self.path.startswith('/org/'):
            from org_http import dispatch
            return dispatch(self, True)
        if self.headers.get('Origin')!=self.server.origin or self.headers.get('X-Field')!='start':
            return self.send_error(403)
        if self.path=='/role-jobs':
            try:
                length=int(self.headers.get('Content-Length',0))
                if not 0<length<=2048:
                    raise ValueError("请求过长或为空")
                data=json.loads(self.rfile.read(length))
                if not isinstance(data,dict):
                    raise ValueError("请求格式错误")
                job=mode_console.launch(self.server,data)
            except (ValueError,TypeError,OSError) as exc:
                return self.respond(json.dumps(dict(error=str(exc))).encode(),'application/json',status=409)
            return self.respond(json.dumps(dict(id=job)).encode(),'application/json')
        if (self.path.startswith('/start/') or self.path.startswith('/retry/')) and mode_console.active(self.server):
            return self.respond(json.dumps(dict(error='角色训练正在运行')).encode(),'application/json',status=409)
        if self.path=='/datasets':
            try:
                length=int(self.headers.get('Content-Length',0))
                if not 0<length<=LIMIT:
                    raise ValueError("文件大小必须在 12 MiB 以内。")
                self.connection.settimeout(20)
                raw=self.rfile.read(length)
                if len(raw)!=length:
                    raise ValueError("文件传输不完整。")
                item=register(raw,unquote(self.headers.get('X-Dataset-Name','')))
            except (ValueError, TypeError, OSError) as exc:
                return self.respond(json.dumps({"error":str(exc)}).encode(),'application/json',status=400)
            return self.respond(json.dumps(item).encode(),'application/json')
        path=self.path.split('/')
        if len(path)==3 and path[1]=='retry' and RUN_ID.fullmatch(path[2]):
            if self.server.process and self.server.process.poll() is None:
                return self.respond(b'{"error":"Another job is running"}','application/json',status=409)
            parent=RUNS/path[2]
            if parent.resolve().parent!=RUNS.resolve() or inspect_run(parent)["state"]!="failed":
                return self.respond(b'{"error":"Only failed jobs can be retried"}','application/json',status=409)
            try:
                request=read_record(parent,"request.json")
                if request["mode"] not in ("plain","ckks","pqc"):
                    raise ValueError("原任务安全模式无效")
                self.server.start_job(request["rounds"],request["mode"],request.get("dataset",{}).get("id","fashion"),retry=request,algorithm=request.get("experiment",{}).get("algorithm","def"),percent=request.get("experiment",{}).get("percent",20))
            except (KeyError,TypeError,ValueError,OSError) as exc:
                return self.respond(json.dumps({"error":str(exc)}).encode(),'application/json',status=409)
            return self.respond(json.dumps({"run":self.server.job.name}).encode(),'application/json')
        if len(path)!=4 or path[:2]!=['','start'] or path[3] not in ('plain','ckks','pqc'):
            return self.send_error(404)
        value=path[2]
        try:
            rounds=validate_rounds(int(value) if value.isascii() and value.isdecimal()
                                   and len(value)<=len(str(MAX_ROUNDS)) else None)
        except ValueError as exc:
            return self.respond(json.dumps({"error":str(exc)}).encode(),'application/json',status=400)
        if self.server.process and self.server.process.poll() is None: return self.send_error(409)
        try:
            self.server.start_job(rounds,path[3],self.headers.get('X-Dataset','fashion_full'),algorithm=self.headers.get('X-Algorithm','def'),percent=int(self.headers.get('X-Keep','20')))
        except ValueError as exc:
            return self.respond(json.dumps({"error":str(exc)}).encode(),'application/json',status=503)
        except OSError:
            self.server.process=None
            return self.send_error(500)
        self.respond(json.dumps({'run':self.server.job.name}).encode(),'application/json')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=0)
    parser.add_argument('--no-browser',action='store_true')
    parser.add_argument('--watch-kit',type=Path,help='Local coordinator kit whose site telemetry should be shown')
    args=parser.parse_args()
    with Console(('127.0.0.1',args.port),UI) as server:
        server.origin='http://127.0.0.1:'+str(server.server_port)
        server.watch_kit=args.watch_kit.resolve() if args.watch_kit else None
        if server.watch_kit and json.loads((server.watch_kit/'kit.json').read_bytes())['role']!='coordinator':
            parser.error('--watch-kit requires a coordinator kit')
        print(server.origin,flush=True)
        if not args.no_browser:
            webbrowser.open(server.origin)
        server.serve_forever()


