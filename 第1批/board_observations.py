"""Read committed round measurements and the worker's own lifecycle events."""
import csv
import json
import math

from workspace import read_record, utc_now


def event(job, component, message):
    with (job / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(time=utc_now(), component=component, message=message), ensure_ascii=False) + "\n")


def complete_lines(job, name):
    path = job / name
    if path.resolve().parent != job.resolve() or not path.is_file():
        return []
    with path.open("rb") as handle:
        return [line.decode("utf-8", errors="replace").rstrip() for line in handle if line.endswith(b"\n")]


def observations(job):
    points = []
    for row in csv.DictReader(complete_lines(job, "progress.csv")):
        try:
            point = dict(round=int(row["round"]), accuracy=100*float(row["test_accuracy"]),
                         loss=float(row["test_loss"]), train_s=float(row["client_train_time_s"]),
                         aggregate_s=float(row["ckks_aggregate_time_s"]), eval_s=float(row["evaluation_time_s"]),
                         bytes=int(row["round_application_serialized_bytes"]), verified=int(row["pqc_verified_uploads"]))
        except (ValueError, KeyError, TypeError):
            break
        if point["round"] != len(points)+1 or not all(math.isfinite(value) for value in point.values()):
            break
        for name in ("mean_upload_ratio","ckks_encrypt_time_s","ckks_decrypt_time_s","ckks_absolute_error_l2","round_total_time_s","model_parameter_count","support_active_packs","public_budget_packs"):
            raw=row.get(name)
            if raw and math.isfinite(float(raw)):
                point[name]=float(raw)
        record=json.loads(row.get("secure_transport_record_json") or "{}")
        point["clients"]=[{k:m.get(k) for k in ("client_id","selected_pack_count","ckks_ciphertext_bytes","ckks_encrypt_ms","upload_bytes")} for m in record.get("client_metrics",[])]
        point["aggregate_ciphertext_bytes"]=record.get("server_metrics",{}).get("aggregate_ciphertext_bytes")
        point["budget_action"]=row.get("public_budget_action")
        points.append(point)
    events = []
    for line in complete_lines(job, "events.jsonl"):
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    if (job/"request.json").is_file():
        request=read_record(job,"request.json")
        events.insert(0,dict(time=request.get("created_utc"),component="作业调度",message="提交训练"))
    if (job/"terminal.json").is_file():
        terminal=read_record(job,"terminal.json")
        message="记录终态：" + str(terminal.get("reason") or terminal.get("state"))
        events.append(dict(time=terminal.get("ended_utc"),component="作业调度",message=message))
    return dict(points=points, events=events, console=complete_lines(job,"log.txt")[-180:])
