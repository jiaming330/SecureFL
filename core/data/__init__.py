from .datasets import load_dataset, get_targets, make_subset
from .noniid import dirichlet_partition, iid_partition

__all__ = ["load_dataset", "get_targets", "make_subset", "dirichlet_partition", "iid_partition"]
