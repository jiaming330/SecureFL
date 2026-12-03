"""Coordinator-owned site state and endpoint-local, payload-free traffic receipts."""
import json
import os
from threading import Lock
from datetime import datetime, timezone
from time import sleep


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def snapshot(path, value):
    tmp=path.with_suffix(".writing")
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False),"utf8")
    for attempt in range(10):
        try:
            os.replace(tmp,path)
            return
        except PermissionError:
            if attempt==9:
                raise
            sleep(.01)


class Observer:
    def __init__(self,folder,job,coordinator):
        self.lock=Lock()
        self.folder=folder
        self.coordinator=coordinator
        self.connections={}
        self.data=dict(job=job["id"],dataset=job["dataset"],algorithm=job["algorithm"],events=[],
                       rounds=job["rounds"],state="waiting",sites={s:dict(state="waiting",round=0)
                       for s in job["sites"]})
        self.path=folder/"live.json"
        if coordinator:
            self.publish()

    def publish(self):
        self.data["updated"]=timestamp()
        for s,conn in self.connections.items():
            self.data["sites"][s]["traffic"]=dict(conn.counters)
        snapshot(self.path,self.data)

    def record(self, event):
        with (self.folder/"traffic.jsonl").open("a",encoding="utf8") as f:
            f.write(json.dumps(dict(utc=timestamp(),**event),allow_nan=False)+"\n")

    def stage(self,site,state,rnd):
        if self.coordinator:
            self.data["sites"][site].update(state=state,round=rnd,updated=timestamp())
            self.data["events"].append(dict(site=site,state=state,round=rnd,time=timestamp()))
            self.data["events"]=self.data["events"][-64:]
            self.publish()

    def frame(self, site, direction, kind, rnd, body, size, elapsed):
        with self.lock:
            self._frame(site,direction,kind,rnd,body,size,elapsed)

    def _frame(self, site, direction, kind, rnd, body, size, elapsed):
        self.record(dict(site=site,direction=direction,kind=kind,round=rnd,
                         payload_bytes=body,frame_bytes=size,elapsed_s=elapsed))
        states={"hello":"authenticating","public":"ready","train":"dispatched","training":"training",
                "upload":"uploading","update":"uploaded","aggregate":"decrypting",
                "delta":"aggregated","evaluate":"evaluating","metrics":"evaluated","finished":"finishing"}
        if self.coordinator:
            if direction=="rx" and kind=="update":
                row=self.data["sites"][site]
                row["upload_s"]=row.get("upload_s",0)+elapsed
            if rnd:
                self.data["state"]="running"
            self.stage(site,states.get(kind,"finishing"),rnd)

    def failed(self, site, exc, rnd):
        with self.lock:
            self._failed(site,exc,rnd)

    def _failed(self, site, exc, rnd):
        if self.coordinator:
            self.data["sites"][site]["error"]=type(exc).__name__
            self.stage(site,"disconnected" if isinstance(exc,(OSError,EOFError)) else "failed",rnd)

    def end(self, state):
        if self.coordinator:
            self.data["state"]=state
            if state=="failed":
                for s in self.data["sites"].values():
                    if s["state"] not in ("rejected","failed","disconnected","finished"):
                        s["state"]="stopped"
            self.publish()

