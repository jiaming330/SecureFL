from typing import Tuple
import copy
import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms


def load_dataset(name: str, data_dir: str, *, augment: bool = False) -> Tuple[Dataset, Dataset, int]:
    """Load MNIST, Fashion-MNIST or CIFAR-10; CIFAR augmentation is opt-in."""
    key = name.upper().replace("_", "-")
    if key == "MNIST":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        train_set = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
        test_set = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
        return train_set, test_set, 10

    if key in {"FASHION-MNIST", "FASHIONMNIST", "FMNIST"}:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,)),
        ])
        train_set = datasets.FashionMNIST(data_dir, train=True, download=True, transform=transform)
        test_set = datasets.FashionMNIST(data_dir, train=False, download=True, transform=transform)
        return train_set, test_set, 10

    if key in {"CIFAR-10", "CIFAR10"}:
        # Historical V13 uses deterministic transforms. V14 may augment training
        # while make_subset(..., deterministic=True) keeps validation separate.
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                (0.4914, 0.4822, 0.4465),
                (0.2470, 0.2435, 0.2616),
            ),
        ])
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            *transform.transforms,
        ]) if augment else transform
        train_set = datasets.CIFAR10(data_dir, train=True, download=True, transform=train_transform)
        train_set.evaluation_transform = transform
        test_set = datasets.CIFAR10(data_dir, train=False, download=True, transform=transform)
        return train_set, test_set, 10

    raise ValueError(f"Unsupported dataset: {name}")


def get_targets(dataset: Dataset) -> torch.Tensor:
    if hasattr(dataset, "targets"):
        return torch.as_tensor(dataset.targets, dtype=torch.long)
    if isinstance(dataset, Subset):
        parent_targets = get_targets(dataset.dataset)
        return parent_targets[torch.as_tensor(dataset.indices, dtype=torch.long)]
    raise ValueError("Dataset does not expose targets.")


def make_subset(dataset: Dataset, indices, *, deterministic: bool = False):
    if deterministic and hasattr(dataset, "evaluation_transform"):
        dataset = copy.copy(dataset)
        dataset.transform = dataset.evaluation_transform
    return Subset(dataset, list(map(int, indices)))
