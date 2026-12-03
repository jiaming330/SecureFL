"""Execute one accepted local job and persist its outcome independently of the UI."""
import os
import sys
from pathlib import Path
from workspace import read_record, utc_now, verified_result, write_record
from board_observations import event


def claim_training_slot(handle):
    handle.seek(0)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def main(job):
    request = read_record(job, "request.json")
    try:
        write_record(job / "started.json", dict(run=job.name, started_utc=utc_now()))
        event(job, "作业调度", "训练进程已启动")
        with (job.parent / ".training.lock").open("a+b") as lock:
            try:
                claim_training_slot(lock)
            except OSError as exc:
                raise RuntimeError("训练资源锁不可用，请先检查现有任务。") from exc
            from train_demo import main as train
            event(job, "作业调度", "已取得本机训练资源")
            train(job, request["rounds"], request["mode"] == "pqc", request.get("dataset"),request.get("experiment"))
            verified_result(job, request)
            event(job, "作业调度", "模型和逐轮结果核验通过")
            write_record(job / "terminal.json", dict(run=job.name, state="done", ended_utc=utc_now()))
    except Exception as exc:
        reason = str(exc) if isinstance(exc, RuntimeError) and "训练资源锁" in str(exc) else type(exc).__name__
        write_record(job / "terminal.json", dict(run=job.name, state="failed", ended_utc=utc_now(), reason=reason))
        event(job, "作业调度", "任务失败：" + reason)
        raise


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
