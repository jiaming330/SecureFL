"""Shared local SGD, public-coordinate EF and CKKS for all three execution modes."""
import hashlib
import math
import time
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "core"))
from crypto.ckks_context import CKKSKeyOwner, CKKSParameters, CKKSPublicEngine, EncryptedPackedVector
from fl.client import FLClient
from fl.detached_start import shifted_local_start
from fl.public_budget import choose_budget
from models import build_model
from sparsification.public_coordinates import PublicCoordinateCodec
from utils.flatten import layer_slices, state_dict_to_vector, vector_to_state_dict

PARAMS = CKKSParameters(8192, (60, 40, 60), 2**40)


def reference(job):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    return build_model(job["model"], job["classes"]).cpu().state_dict()


def codec(job, state, rnd, packs=None):
    adaptive = job["algorithm"] == "adaptive"
    if adaptive:
        policy = job["public_budget"]
        if type(packs) is not int or not policy["min_packs"] <= packs <= policy["max_packs"]:
            raise ValueError("Invalid round pack budget")
    elif packs is not None:
        raise ValueError("Unexpected budget for a fixed-budget job")
    if job["algorithm"] == "full":
        return None
    head = "classifier" if job["model"] == "CIFAR_SMALL_CNN" else "net.5"
    n = sum(t.numel() for t in state.values())
    policy = dict(kind="filter_uniform" if adaptive else "coordinate", schedule_seed=1601,
                  protected_parameters=[head + ".weight", head + ".bias"])
    return PublicCoordinateCodec(n, layer_slices(state), 4096, packs or math.ceil(math.ceil(n/4096)*0.2),
                                 policy, rnd, model_shapes={k:t.shape for k,t in state.items()})


def as_wire(values):
    arr = np.asarray(values, dtype="<f4")
    if not np.isfinite(arr).all():
        raise ValueError("Nonfinite model or update")
    return arr.tobytes()


def vector(data, length):
    if len(data) != length * 4:
        raise ValueError("Model length mismatch")
    arr = np.frombuffer(data, dtype="<f4").copy()
    if not np.isfinite(arr).all():
        raise ValueError("Nonfinite vector")
    return torch.from_numpy(arr)


def normalize_images(job, images):
    x = torch.from_numpy(images).float().div_(255)
    if job["model"] == "CIFAR_SMALL_CNN":
        x = x.permute(0,3,1,2)
        return x.sub_(torch.tensor([.4914,.4822,.4465]).view(3,1,1)).div_(torch.tensor([.2470,.2435,.2616]).view(3,1,1))
    x = x.unsqueeze(1)
    if job["dataset"] in ("fashion","fashion_full"):
        return x.sub_(.2860).div_(.3530)
    if job["dataset"] == "mnist_full":
        return x.sub_(.1307).div_(.3081)
    return x


def local_order(size, site_index):
    order = np.random.default_rng(4200 + site_index).permutation(size)
    return order, max(1, size//10)


class PublicValidation:
    """Reconstruct only the public benchmark holdouts used by the demo shard recipe."""
    def __init__(self, job):
        from local_datasets import lookup
        entry, path = lookup(job["dataset"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != job["public_dataset_sha256"] or entry["sha256"] != job["public_dataset_sha256"]:
            raise ValueError("Public validation dataset identity mismatch")
        with np.load(path, allow_pickle=False) as arrays:
            labels = arrays["labels"]
            shards = np.array_split(np.random.default_rng(42).permutation(len(labels)), len(job["sites"]))
            parts = []
            for index, shard in enumerate(shards):
                order, size = local_order(len(shard), index)
                parts.append(shard[order[:size]])
            indices = np.concatenate(parts)
            self.indices_sha256 = hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest()
            self.data = torch.utils.data.TensorDataset(normalize_images(job, arrays["images"][indices]),
                                                      torch.from_numpy(labels[indices].astype(np.int64)))
        self.model = build_model(job["model"], job["classes"]).eval()

    @torch.inference_mode()
    def loss(self, state):
        self.model.load_state_dict(state)
        loss = 0.
        for x, y in torch.utils.data.DataLoader(self.data, batch_size=128):
            loss += torch.nn.functional.cross_entropy(self.model(x), y, reduction="sum").item()
        loss /= len(self.data)
        if not math.isfinite(loss):
            raise ValueError("Nonfinite public validation loss")
        return loss


class Site:
    def __init__(self, job, site, data):
        self.job, self.site = job, site
        self.state = reference(job)
        with np.load(data, allow_pickle=False) as f:
            images, labels = f["images"], f["labels"]
        rgb = job["model"] == "CIFAR_SMALL_CNN"
        if (images.dtype != np.uint8 or images.shape[1:] != ((32,32,3) if rgb else (28,28))
                or labels.shape != (len(images),) or labels.dtype.kind not in "iu"
                or len(images) < 10 or labels.min() < 0 or labels.max() >= job["classes"]):
            raise ValueError("Local NPZ incompatible with the job")
        # Stable disjoint, site-local evaluation split.
        order, holdout = local_order(len(images), job["sites"].index(site))
        x = normalize_images(job, images[order])
        y = torch.from_numpy(labels[order].astype(np.int64))
        self.validation = torch.utils.data.TensorDataset(x[:holdout], y[:holdout])
        train = torch.utils.data.TensorDataset(x[holdout:], y[holdout:])
        self.client = FLClient(job["sites"].index(site), train, job["model"], job["classes"], "cpu", 32, .02, 1)
        self.count = len(train)
        self.residual = torch.zeros_like(state_dict_to_vector(self.state))
        self.owner = CKKSKeyOwner(PARAMS) if site == job["sites"][0] else None

    def setup(self, public):
        self.engine = CKKSPublicEngine(public, PARAMS)

    def update(self, data, rnd, total, packs=None):
        weights = vector(data, len(self.residual))
        torch.manual_seed(42000 + rnd*32 + self.client.client_id)
        start = vector_to_state_dict(weights, self.state)
        if self.job["algorithm"] == "def":
            start, _ = shifted_local_start(start, self.residual if rnd > 1 else None, self.job["def_lambda"])
        started = time.perf_counter_ns()
        update = self.client.local_train(start).vector
        self.sgd_interval = (started, time.perf_counter_ns())
        layout = codec(self.job, self.state, rnd, packs)
        if layout:
            corrected = update + self.residual
            update = layout.encode(corrected)
            self.residual = corrected - layout.decode(update)
        if not torch.isfinite(update).all() or total < self.count:
            raise ValueError("Invalid update or cohort size")
        return self.engine.encrypt(update.numpy(), scale=self.count/total).serialize()

    def evaluate(self, data):
        model = build_model(self.job["model"], self.job["classes"])
        model.load_state_dict(vector_to_state_dict(vector(data,len(self.residual)), self.state))
        model.eval()
        correct = 0
        with torch.inference_mode():
            for x,y in torch.utils.data.DataLoader(self.validation,batch_size=64):
                correct += int((model(x).argmax(1)==y).sum())
        return dict(correct=correct,n=len(self.validation))


def packed(data, length):
    payload = EncryptedPackedVector.deserialize(data)
    if (payload.vector_length != length or payload.pack_size != 4096 or
            set(payload.packs) != set(range(math.ceil(length/4096)))):
        raise ValueError("CKKS layout mismatch")
    return payload


def train(job, peers, public, output, mode, collect_updates=None):
    state = reference(job)
    weights = state_dict_to_vector(state)
    engine = CKKSPublicEngine(public, PARAMS)
    total = sum(p.count for p in peers)
    for p in peers:
        p.setup(public)
    validation = PublicValidation(job) if job['algorithm'] == 'adaptive' else None
    rows = []
    for rnd in range(1, job["rounds"]+1):
        decision = choose_budget(job["public_budget"], rows, rnd) if validation else {}
        packs = decision.get("public_budget_packs")
        layout = codec(job, state, rnd, packs)
        length = layout.output_length if layout else len(weights)
        model = as_wire(weights)
        if collect_updates is None:
            payloads = [p.update(model, rnd, total, packs) for p in peers]
        else:
            payloads = collect_updates(peers, model, rnd, total, packs)
        combined = engine.aggregate([packed(buf,length) for buf in payloads])
        clear = peers[0].decrypt(combined, rnd)
        delta = vector(clear, length)
        weights += layout.decode(delta) if layout else delta
        metrics = [p.evaluate(as_wire(weights)) for p in peers]
        if any(type(m.get("n")) is not int or type(m.get("correct")) is not int or
               not 0 <= m["correct"] <= m["n"] or m["n"] <= 0 for m in metrics):
            raise ValueError("Invalid evaluation counts")
        row = dict(round=rnd, correct=sum(m["correct"] for m in metrics), validation=sum(m["n"] for m in metrics),
                   uploaded_ciphertext_bytes=sum(map(len,payloads)), encoded_scalars=length)
        if layout:
            row.update(packs=layout.budget, support_sha256=layout.support_sha256)
        if validation:
            row.update(decision, evaluation_split="validation",
                       test_loss=validation.loss(vector_to_state_dict(weights, state)),
                       public_validation_n=len(validation.data), public_validation_indices_sha256=validation.indices_sha256)
        rows.append(row)
        print("Round",rnd,row,flush=True)
    out = output/"model.pt"
    torch.save(dict(model=job["model"],classes=job["classes"],global_state=vector_to_state_dict(weights,state)),out)
    return dict(job=job["id"],mode=mode,dataset=job["dataset"],algorithm=job["algorithm"],
                site_execution="parallel_synchronous" if collect_updates else "serial_simulation",
                coordinator_pid=os.getpid(),sites=[dict(site=p.site,pid=p.pid,train=p.count) for p in peers],
                rounds=rows,model_sha256=hashlib.sha256(out.read_bytes()).hexdigest())


class LocalPeer(Site):
    pid = os.getpid()
    def decrypt(self, combined, rnd):
        return as_wire(self.owner.decrypt(combined))

