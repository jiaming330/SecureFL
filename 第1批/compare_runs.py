"""Compare verified local tasks with the same inputs, partition, preset and budget."""
import hashlib
import json
from workspace import inspect_run, read_record, RUN_ID


def load_arm(job):
    state = inspect_run(job)
    if state["state"] != "done":
        raise ValueError("所选任务尚无可核验的完整结果。")
    if state["legacy"]:
        raise ValueError("旧任务缺少启动记录，可单独导出查看。")
    req = read_record(job, "request.json")
    result = read_record(job, "result.json")
    sample = req.get("samples_sha256")
    preset = req.get("preset")
    if not isinstance(sample, str) or len(sample) != 64 or any(c not in "0123456789abcdef" for c in sample):
        raise ValueError("缺少有效的样本摘要。")
    if not isinstance(preset, dict) or not all(isinstance(preset.get(k), dict)
            for k in ("dataset", "model", "training", "ckks", "research_protocol")):
        raise ValueError("启动记录缺少完整预设。")
    split = job / "data_indices.npz"
    if not split.is_file() or split.resolve().parent != job.resolve():
        raise ValueError("缺少可核对的数据划分文件。")
    split_digest = hashlib.sha256(split.read_bytes()).hexdigest()
    if split_digest != read_record(job, "data_indices.sha256.json")["sha256"]:
        raise ValueError("实际数据划分与任务记录不一致。")
    identity = dict(samples_sha256=sample, split_sha256=split_digest, rounds=req["rounds"],
                    preset_sha256=hashlib.sha256(json.dumps(preset, sort_keys=True, separators=(",", ":"),
                                                           allow_nan=False).encode()).hexdigest())
    metrics = [{"round": r["round"], "accuracy_pct": r["accuracy"], "application_bytes": r["bytes"],
                "verified_uploads": r["verified"]} for r in result["rounds"]]
    return identity, {"experiment":req.get("experiment"),"run": job.name, "mode": result["mode"], "rounds": metrics,
                      "final_accuracy_pct": metrics[-1]["accuracy_pct"],
                      "total_application_bytes": sum(r["application_bytes"] for r in metrics),
                      "total_verified_uploads": sum(r["verified_uploads"] for r in metrics)}


def compare(root, reference, candidate):
    if reference == candidate:
        raise ValueError("请选择两个不同的任务。")
    arms = []
    identities = []
    for name in (reference, candidate):
        job = root / name
        if not RUN_ID.fullmatch(name) or not job.is_dir() or job.resolve().parent != root.resolve():
            raise ValueError("找不到指定任务。")
        identity, arm = load_arm(job)
        arms.append(arm)
        identities.append(identity)
    labels = {"samples_sha256": "样本", "split_sha256": "客户端或验证集划分",
              "rounds": "训练轮数", "preset_sha256": "训练预设"}
    mismatch = [label for key, label in labels.items() if identities[0][key] != identities[1][key]]
    if mismatch:
        raise ValueError("以下条件不同，无法配对：" + "、".join(mismatch))
    a, b = arms
    return {"scope": "single_machine_public_sample", "matched": identities[0],
            "reference": a, "candidate": b, "candidate_minus_reference": {
                "final_accuracy_pp": b["final_accuracy_pct"] - a["final_accuracy_pct"],
                "saving_pct": 100*(1-b["total_application_bytes"]/a["total_application_bytes"]) if a["total_application_bytes"] else None,
                "application_bytes": b["total_application_bytes"] - a["total_application_bytes"],
                "verified_uploads": b["total_verified_uploads"] - a["total_verified_uploads"]},
            "cost_scope": "训练器记录的应用层字节。CKKS 单独模式的上传及返回包含估算，后量子模式使用协议回执。"}
