"""Local run records and verified exports for the packaged field workload."""
import csv
import hashlib
import io
import json
import math
import os
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
RUN_ID = re.compile(r"[0-9a-f]{32}")
MAX_ROUNDS = 100


def validate_rounds(value):
    if type(value) is not int or not 1 <= value <= MAX_ROUNDS:
        raise ValueError(f"请输入 1–{MAX_ROUNDS} 之间的整数轮数。")
    return value


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_record(path, payload):
    temporary = path.with_suffix("." + uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), "utf-8")
    os.replace(temporary, path)


def read_record(job, name):
    path = job / name
    if path.resolve().parent != job.resolve():
        raise ValueError("任务文件位置异常")
    return json.loads(path.read_text("utf-8"))


def verified_result(job, request):
    result = read_record(job, "result.json")
    if result["run"] != job.name or result["mode"] not in ("ckks", "pqc","plain"):
        raise ValueError("结果与任务身份不符")
    rounds = result["rounds"]
    if not isinstance(rounds, list):
        raise ValueError("结果轮数异常")
    validate_rounds(len(rounds))
    if request and (result["mode"] != request["mode"] or len(rounds) != validate_rounds(request["rounds"])):
        raise ValueError("结果与启动参数不符")
    if request and request.get("experiment") and result.get("experiment")!=request["experiment"]:
        raise ValueError("实验配置与启动记录不符")
    selection = request.get("dataset") if request else None
    if selection and (result.get("dataset") != selection or request["samples_sha256"]!=selection["sha256"]):
        raise ValueError("结果与任务数据集不符")
    if selection and selection["id"] != "fashion":
        counts=result["counts"]
        if len(counts)!=3 or any(type(x)!=int or x<10 for x in counts) or sum(counts)!=selection["samples"]-selection["validation"]:
            raise ValueError("参与方样本数与所选数据集不符")
    elif result["counts"] != [117, 190, 233]:
        raise ValueError("参与方样本数与预设不符")
    for i, row in enumerate(rounds, 1):
        if (row["round"] != i or not math.isfinite(row["accuracy"]) or not 0 <= row["accuracy"] <= 100
                or type(row["bytes"]) is not int or row["bytes"] < 0
                or row["verified"] != (3 if result["mode"] == "pqc" else 0)
                or not isinstance(row["messages"], list)):
            raise ValueError("轮次指标或认证上传数异常")
    if selection and selection.get("test"):
        test=result.get("official_test",{})
        accuracy=test.get("accuracy_pct")
        if (test.get("samples")!=selection["test"] or type(accuracy) not in (int,float)
                or not 0 <= accuracy <= 100):
            raise ValueError("独立测试集样本数或末轮指标异常")
    if "evaluation" in result:
        evaluation=result["evaluation"]
        matrix=evaluation["counts"]
        size=result["dataset"]["classes"]
        if (evaluation["split"]!="validation" or len(matrix)!=size
            or any(len(row)!=size or any(type(n)!=int or n<0 for n in row) for row in matrix)):
            raise ValueError("混淆矩阵类别或计数无效")
        total=sum(map(sum,matrix))
        if (total!=result["dataset"]["validation"] or total!=evaluation["samples"] or not total
            or abs(100*sum(matrix[i][i] for i in range(size))/total-rounds[-1]["accuracy"])>1e-5):
            raise ValueError("混淆矩阵与验证集或末轮精度不符")
    model_path = job / "model_final.pt"
    if model_path.resolve().parent != job.resolve():
        raise ValueError("模型位置异常")
    model = model_path.read_bytes()
    if not model or len(model) != result["model_bytes"] or hashlib.sha256(model).hexdigest() != result["sha256"]:
        raise ValueError("模型长度或 SHA-256 与结果记录不符")
    return result, model


def inspect_run(job, active=False):
    row = {"run": job.name, "state": "unconfirmed", "created_utc": None, "mode": None}
    try:
        request = None
        if (job / "request.json").exists():
            request = read_record(job, "request.json")
            if request["run"] != job.name:
                raise ValueError("启动记录身份不符")
            row["experiment"]=request.get("experiment")
            row.update(mode=request["mode"], created_utc=request["created_utc"], samples_sha256=request.get("samples_sha256"))
            row["dataset_name"] = request.get("dataset",{}).get("name","Fashion-MNIST")
        if (job / "started.json").is_file():
            started=read_record(job,"started.json")
            if started.get("run")!=job.name:
                raise ValueError("启动时间回执与任务身份不符")
            row["started_utc"]=started["started_utc"]
        if active:
            return dict(row, state="running")
        if (job / "terminal.json").exists():
            terminal = read_record(job, "terminal.json")
            if terminal["run"] != job.name or terminal["state"] not in ("done", "failed"):
                raise ValueError("任务终态异常")
            row["ended_utc"] = terminal.get("ended_utc")
            if terminal["state"] == "failed":
                return dict(row, state="failed", reason=terminal["reason"])
        elif request or not (job / "result.json").exists():
            return dict(row, reason="缺少可核对的终态回执，请检查此任务日志。")
        result, _ = verified_result(job, request)
        return dict(row, state="done", mode=result["mode"], rounds=len(result["rounds"]),
                    sha256=result["sha256"], legacy=request is None)
    except (ValueError, KeyError, TypeError, OSError, OverflowError) as exc:
        return dict(row, state="invalid", reason=str(exc) if isinstance(exc, ValueError) else "任务文件缺失或格式异常")


def export_result(job, kind):
    request = read_record(job, "request.json") if (job / "request.json").exists() else None
    result, model = verified_result(job, request)
    if kind == "model":
        return model
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    columns = ("round", "accuracy", "bytes", "verified")
    writer.writerow(("round", "validation_accuracy_percent", "application_bytes", "verified_uploads"))
    writer.writerows([r[c] for c in columns] for r in result["rounds"])
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("rounds.csv", table.getvalue())
        archive.writestr("result.json", json.dumps(result, indent=2, allow_nan=False))
        if request:
            archive.writestr("request.json", json.dumps(request, indent=2, allow_nan=False))
            archive.writestr("terminal.json", json.dumps(read_record(job, "terminal.json"), indent=2))
    return buffer.getvalue()
