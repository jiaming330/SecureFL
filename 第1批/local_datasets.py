"""Bounded, local-only image classification datasets for the workbench."""
import hashlib
import io
import json
import math
import os
import re
import zipfile
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
STORE = ROOT / "local_data"
LIMIT = 12 * 1024 * 1024
BUILTIN = dict(id="fashion", name="Fashion-MNIST 公开样例", samples=600, classes=10,
               validation=60, sha256="1480b203c44693245de6cd97f23b845cf04be7a418bd1992d1776a0409cd819b")


def describe(raw, name):
    import numpy as np
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 48 or not name.isprintable():
        raise ValueError("请为数据集填写 1–48 个可显示字符。")
    if len(raw) > LIMIT:
        raise ValueError("NPZ 文件超过 12 MiB。")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if sorted(z.namelist()) != ["images.npy", "labels.npy"]:
            raise ValueError("NPZ 应只包含 images 和 labels 两个数组。")
        for item in z.infolist():
            if item.file_size > LIMIT or item.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                raise ValueError("数组大小或压缩格式不受支持。")
            with z.open(item) as stream:
                version = np.lib.format.read_magic(stream)
                if version not in ((1, 0), (2, 0)):
                    raise ValueError("仅支持 NPY 1.0 或 2.0。")
                header = (np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0)
                shape, _, dtype = header(stream)
                if not shape or not 100 <= shape[0] <= 10000:
                    raise ValueError("请提供 100–10000 张图像和相应标签。")
                if item.filename == "images.npy":
                    if shape[1:] != (28, 28) or dtype != np.uint8:
                        raise ValueError("images 需要 uint8，形状为 N×28×28。")
                    n = shape[0]
                elif len(shape) != 1 or dtype.kind not in "iu":
                    raise ValueError("labels 需要一维整数数组。")
                if math.prod(shape)*dtype.itemsize != item.file_size-stream.tell():
                    raise ValueError("数组内容与头部长度不符。")
    with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
        labels = arrays["labels"]
        if len(labels)!=n or int(labels.min())<0 or int(labels.max())>9:
            raise ValueError("每张图像需要一个 0–9 范围内的整数标签。")
        counts = np.bincount(labels.astype(np.int64))
        k = len(counts)
        if k < 2 or min(counts)==0:
            raise ValueError("需要 2–10 个连续类别，从 0 开始编号。")
        validation = n//10
        if any(int(c)<=validation//k+int(i<validation%k) for i,c in enumerate(counts)):
            raise ValueError("部分类别样本不足以同时保留分层验证样本和训练样本。")
        _ = arrays["images"]  # check decompression and CRC before registering
    digest = hashlib.sha256(raw).hexdigest()
    return dict(id=digest,name=name.strip(),samples=n,classes=k,validation=validation,sha256=digest)


def register(raw, name):
    try:
        info = describe(raw, name)
    except (EOFError, zipfile.BadZipFile, OSError, NotImplementedError, RuntimeError, SyntaxError) as exc:
        raise ValueError("无法读取 NPZ，请检查文件完整性。") from exc
    STORE.mkdir(exist_ok=True)
    if (STORE/(info["id"]+".json")).is_file():
        old, path=lookup(info["id"])
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==info["sha256"]:
            return old
    for suffix, data in ((".npz",raw),(".json",json.dumps(info,ensure_ascii=False).encode())):
        temp = STORE / (uuid4().hex + ".tmp")
        temp.write_bytes(data)
        os.replace(temp, STORE / (info["id"]+suffix))
    return info


FULL_IDS = ("fashion_full", "cifar10_full", "mnist_full", "kmnist_full")

def configure(preset, entry):
    if entry["id"] == "fashion":
        return
    preset["dataset"].update(name=entry["id"] if entry["id"] in FULL_IDS else "local_grayscale",data_dir=entry["sha256"])
    preset["research_protocol"]["validation_size"]=entry["validation"]
    if entry["id"] in FULL_IDS:
        preset["model"]["name"]=entry["model"]
        preset["research_protocol"]["evaluate_test_at_end"]=True
        if entry["id"]=="cifar10_full":
            preset["public_coordinates"]["protected_parameters"]=["classifier.weight","classifier.bias"]

def lookup(key):
    if key in FULL_IDS:
        directory=ROOT/"benchmarks"
        entry=json.loads((directory/(key+".json")).read_text("utf8"))
        if entry["id"]!=key:
            raise ValueError("公开数据集身份不一致")
        return entry,directory/(key+".npz")
    if key == "fashion":
        return BUILTIN.copy(), ROOT/"samples.npz"
    if key == "patterns":
        info=json.loads((ROOT/"patterns.json").read_text("utf-8"))
        return info, ROOT/"patterns.npz"
    if not isinstance(key,str) or not re.fullmatch(r"[0-9a-f]{64}",key):
        raise ValueError("数据集编号无效。")
    try:
        info=json.loads((STORE/(key+".json")).read_text("utf-8"))
        if info["id"]!=key or info["sha256"]!=key:
            raise ValueError("数据集登记摘要不一致。")
        return info, STORE/(key+".npz")
    except (FileNotFoundError, KeyError) as exc:
        raise ValueError("找不到已登记的数据集。") from exc


def catalog():
    items=[lookup(key)[0] for key in FULL_IDS if (ROOT/"benchmarks"/(key+".json")).is_file()]
    items.append(lookup("patterns")[0])
    for p in sorted(STORE.glob("*.json")):
        try:
            items.append(lookup(p.stem)[0])
        except (ValueError, OSError):
            continue
    return items
