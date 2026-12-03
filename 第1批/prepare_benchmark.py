"""Prepare one verified full dataset from local official archives."""
import argparse
import gzip
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from torchvision.datasets import CIFAR10, FashionMNIST, KMNIST, MNIST

SPECS = {
    "fashion_full": ("Fashion-MNIST", FashionMNIST),
    "cifar10_full": ("CIFAR-10", CIFAR10),
    "mnist_full": ("MNIST", MNIST),
    "kmnist_full": ("KMNIST", KMNIST),
}

def prepare(key, source):
    name, cls = SPECS[key]
    target = Path(__file__).resolve().parent / "benchmarks"
    target.mkdir(exist_ok=True)
    arrays = {}
    for train in (True,False):
        prefix = "" if train else "test_"
        n = (50000 if cls is CIFAR10 else 60000) if train else 10000
        if cls is CIFAR10:
            # torchvision verifies individual published batch hashes before loading.
            dataset=cls(str(source),train=train,download=False)
            images=dataset.data
            labels=np.array(dataset.targets)
        else:
            parts=[]
            for filename, expected in cls.resources[(0 if train else 2):(2 if train else 4)]:
                raw=(source/filename).read_bytes()
                if hashlib.md5(raw).hexdigest()!=expected:
                    raise ValueError(f"{filename}: official checksum mismatch")
                data=gzip.decompress(raw)
                magic,count=struct.unpack(">II",data[:8])
                if count!=n: raise ValueError("Wrong split size")
                if magic==2051 and struct.unpack(">II",data[8:16])==(28,28):
                    parts.append(np.frombuffer(data[16:],dtype=np.uint8).reshape(n,28,28))
                elif magic==2049:
                    parts.append(np.frombuffer(data[8:],dtype=np.uint8))
                else: raise ValueError("Unexpected IDX header")
            images,labels=parts
        if len(images)!=n or labels.shape!=(n,) or set(np.unique(labels))!=set(range(10)):
            raise ValueError("Incomplete image classification split")
        arrays[prefix+"images"]=images
        arrays[prefix+"labels"]=labels.astype(np.uint8)
    path=target/(key+".npz")
    np.savez_compressed(path,**arrays)
    entry=dict(id=key,name=name+" · 完整版",samples=len(arrays["labels"]),validation=len(arrays["labels"])//10,
               test=10000,classes=10,model="CIFAR_SMALL_CNN" if cls is CIFAR10 else "MLP",
               shape=list(arrays["images"].shape[1:]),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (target/(key+".json")).write_text(json.dumps(entry,ensure_ascii=False,indent=2),"utf8")
    print(key,entry["samples"],entry["sha256"],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key",choices=SPECS)
    parser.add_argument("source",type=Path)
    args=parser.parse_args()
    prepare(args.key,args.source)
