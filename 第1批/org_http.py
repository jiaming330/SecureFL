import argparse
import json
import os
import sys
import webbrowser
from http.server import HTTPServer,BaseHTTPRequestHandler
from pathlib import Path
from org_portal import Portal,ROOT

def dispatch(h,post):
    try:
        origin="http://127.0.0.1:"+str(h.server.server_port)
        if h.headers.get("Host")!=origin.split("//")[1]: raise ValueError("需要使用本机地址打开")
        if post and (h.headers.get("Origin")!=origin or h.headers.get("X-Field")!="start"): raise ValueError("需要从本地页面操作")
        portal=getattr(h.server,"portal",None)
        if portal is None:
            default=Path(os.getenv("LOCALAPPDATA",str(Path.home())))/"SecureFL-PQ-Org"/"central"
            portal=Portal(Path(os.getenv("SECUREFL_ORG_CENTRAL",default)),"central")
            h.server.portal=portal
        parts=h.path.strip("/").split("/")[1:]
        if not parts and not post: return h.respond((ROOT/"org.html").read_bytes(),"text/html;charset=utf-8")
        if parts==["state"] and not post: return h.respond(json.dumps(portal.status()).encode(),"application/json")
        if not post:
            name,body=portal.download(parts)
            return h.respond(body,"application/octet-stream",name)
        n=int(h.headers.get("Content-Length",0))
        if not 0<n<=65536 or len(parts)!=1: raise ValueError("无效请求")
        portal.action(parts[0],json.loads(h.rfile.read(n)))
        return h.respond(b"{}","application/json")
    except Exception as exc:
        return h.respond(json.dumps({"error":str(exc) or type(exc).__name__}).encode(),"application/json",status=400)

class LocalUI(BaseHTTPRequestHandler):
    def respond(self,body,mime,filename=None,status=200):
        self.send_response(status)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Frame-Options","DENY")
        if filename:self.send_header("Content-Disposition",'attachment; filename="'+filename+'"')
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self): dispatch(self,False)
    def do_POST(self): dispatch(self,True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path(os.getenv("LOCALAPPDATA",str(Path.home())))/"SecureFL-PQ-Org"/"site")
    parser.add_argument("--no-browser",action="store_true")
    args=parser.parse_args()
    with HTTPServer(("127.0.0.1",0),LocalUI) as server:
        server.portal=Portal(args.root,"site")
        address="http://127.0.0.1:"+str(server.server_port)+"/org"
        print(address,flush=True)
        if not args.no_browser:webbrowser.open(address)
        server.serve_forever()

