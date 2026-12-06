"""Dataset loading and non-IID (Dirichlet) client partitioning.

The same (dataset, seed) pair always yields the *same* client partition, root set and
malicious-client assignment, so every aggregation method is compared on identical data.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torchvision
import torchvision.transforms as T


@dataclass
class FederatedData:
    """Containers moved to GPU once; the engine samples local batches from them."""
    client_x: List[torch.Tensor]      # per-client images [n_i, C, H, W]
    client_y: List[torch.Tensor]      # per-client labels [n_i]
    test_x: torch.Tensor
    test_y: torch.Tensor
    root_x: torch.Tensor               # small clean server-side set (FLTrust only)
    root_y: torch.Tensor
    num_classes: int
    malicious_ids: List[int]


def _dirichlet_partition(labels: np.ndarray, num_clients: int, alpha: float,
                          rng: np.random.Generator) -> List[np.ndarray]:
    """Partition sample indices into ``num_clients`` shards with Dirichlet(alpha) class proportions."""
    num_classes = int(labels.max()) + 1
    client_indices: List[List[int]] = [[] for _ in range(num_clients)]
    for c in range(num_classes):
        idx_c = np.where(labels == c)[0]
        rng.shuffle(idx_c)
        proportions = rng.dirichlet(np.full(num_clients, alpha))
        # exact split of the shuffled class indices according to proportions
        cuts = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
        for client_id, shard in enumerate(np.split(idx_c, cuts)):
            client_indices[client_id].extend(shard.tolist())
    return [np.array(sorted(ix), dtype=np.int64) for ix in client_indices]


def load_federated_data(dataset: str, num_clients: int, alpha: float, seed: int,
                        root_size: int, num_malicious: int, data_dir: str = "~/data",
                        device: torch.device | None = None) -> FederatedData:
    device = device or torch.device("cpu")

    if dataset.lower() == "cifar10":
        transform = T.Compose([T.ToTensor(), T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))])
        train = torchvision.datasets.CIFAR10(data_dir, train=True, download=True, transform=transform)
        test = torchvision.datasets.CIFAR10(data_dir, train=False, download=True, transform=transform)
        num_classes = 10
    elif dataset.lower() == "fmnist":
        transform = T.Compose([T.ToTensor(), T.Normalize((0.2860,), (0.3530,))])
        train = torchvision.datasets.FashionMNIST(data_dir, train=True, download=True, transform=transform)
        test = torchvision.datasets.FashionMNIST(data_dir, train=False, download=True, transform=transform)
        num_classes = 10
    else:
        raise ValueError(f"unknown dataset {dataset}")

    # Materialise tensors once (normalised floats) -- 50k images fit comfortably in RAM/GPU.
    train_x = torch.stack([train[i][0] for i in range(len(train))])
    train_y = torch.tensor([train[i][1] for i in range(len(train))], dtype=torch.long)
    test_x = torch.stack([test[i][0] for i in range(len(test))])
    test_y = torch.tensor([test[i][1] for i in range(len(test))], dtype=torch.long)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_x))
    root_idx, rest_idx = perm[:root_size], perm[root_size:]

    # Root set = clean server-side data used *only* by FLTrust.
    root_x, root_y = train_x[root_idx].to(device), train_y[root_idx].to(device)

    shards = _dirichlet_partition(train_y[rest_idx].numpy(), num_clients, alpha, rng)
    client_x = [train_x[rest_idx][ix].to(device) for ix in shards]
    client_y = [train_y[rest_idx][ix].to(device) for ix in shards]

    # Malicious clients are chosen uniformly at random from the client population.
    malicious_ids = sorted(rng.choice(num_clients, size=num_malicious, replace=False).tolist())

    return FederatedData(
        client_x=client_x, client_y=client_y,
        test_x=test_x.to(device), test_y=test_y.to(device),
        root_x=root_x, root_y=root_y,
        num_classes=num_classes, malicious_ids=malicious_ids,
    )


def label_distribution(client_y: List[torch.Tensor], num_classes: int) -> np.ndarray:
    """Return a [num_clients, num_classes] count matrix (used for heterogeneity statistics)."""
    out = np.zeros((len(client_y), num_classes), dtype=np.int64)
    for i, y in enumerate(client_y):
        counts = torch.bincount(y.cpu(), minlength=num_classes).numpy()
        out[i] = counts
    return out
