import os
import random
import numpy as np
import torch
from contextlib import contextmanager


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


@contextmanager
def isolated_random_state(seed=None):
    """Keep diagnostics from changing future batches; optionally seed a local step."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):
            if seed is not None:
                random.seed(int(seed))
                np.random.seed(int(seed) % (2 ** 32))
                torch.manual_seed(int(seed))
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
