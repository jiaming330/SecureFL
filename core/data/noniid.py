from typing import Dict, List
import numpy as np


def iid_partition(labels, num_clients: int, seed: int = 42) -> Dict[int, List[int]]:
    """Deterministically split shuffled examples as evenly as possible."""
    if num_clients < 1:
        raise ValueError("num_clients must be at least 1")
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(labels))
    return {
        cid: split.astype(int).tolist()
        for cid, split in enumerate(np.array_split(indices, num_clients))
    }


def dirichlet_partition(
    labels,
    num_clients: int,
    alpha: float,
    seed: int = 42,
    min_size: int = 10,
    max_attempts: int = 100,
) -> Dict[int, List[int]]:
    """Class-wise Dirichlet non-IID partition.

    Smaller alpha means stronger statistical heterogeneity across clients.
    """
    if alpha <= 0:
        raise ValueError("Dirichlet alpha must be positive")
    if num_clients < 1:
        raise ValueError("num_clients must be at least 1")
    if min_size < 1 or len(labels) < num_clients * min_size:
        raise ValueError("Dataset is too small for the requested client minimum")
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    num_classes = int(labels.max()) + 1
    all_indices = np.arange(len(labels))

    best = None
    for _ in range(max_attempts):
        client_indices = [[] for _ in range(num_clients)]
        for cls in range(num_classes):
            cls_indices = all_indices[labels == cls]
            rng.shuffle(cls_indices)
            proportions = rng.dirichlet(np.repeat(alpha, num_clients))
            split_points = (np.cumsum(proportions)[:-1] * len(cls_indices)).astype(int)
            for cid, split in enumerate(np.split(cls_indices, split_points)):
                client_indices[cid].extend(split.tolist())
        if min(len(v) for v in client_indices) >= min_size:
            break
        if best is None or min(map(len, client_indices)) > min(map(len, best)):
            best = client_indices
    else:
        # Strong heterogeneity with many clients can leave empty clients for a
        # very long time. Deterministically repair the best sampled partition
        # by moving examples from the largest clients while preserving a
        # disjoint and complete partition.
        client_indices = best
        for cid in range(num_clients):
            while len(client_indices[cid]) < min_size:
                donor = max(range(num_clients), key=lambda index: len(client_indices[index]))
                if len(client_indices[donor]) <= min_size:
                    raise RuntimeError("Unable to repair Dirichlet partition")
                client_indices[cid].append(client_indices[donor].pop())

    for v in client_indices:
        rng.shuffle(v)
    return {cid: idxs for cid, idxs in enumerate(client_indices)}
