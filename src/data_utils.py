"""Shared dataset loading and label-budget sampling utilities."""

import json
from pathlib import Path
import random

from torchvision.datasets import EuroSAT

DATA_DIR = Path("data")
SPLITS_PATH = Path("splits/splits.json")
LABEL_BUDGETS = [10, 50, 200, None]  # None means all training labels


def load_splits(splits_path: Path = SPLITS_PATH) -> dict:
    """Load the locked train/val/test split dictionary from disk."""
    with splits_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_eurosat(transform=None) -> EuroSAT:
    """Load the local EuroSAT dataset."""
    return EuroSAT(root=str(DATA_DIR), download=False, transform=transform)


def sample_train_indices(
    train_indices: list[int],
    targets: list[int],
    labels_per_class: int | None,
    seed: int = 42,
) -> list[int]:
    """Return a stratified subset of ``train_indices`` with ``k`` labels per class.

    If ``labels_per_class`` is ``None``, all ``train_indices`` are returned.
    """
    if labels_per_class is None:
        return list(train_indices)

    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {}
    for idx in train_indices:
        by_class.setdefault(targets[idx], []).append(idx)

    sampled: list[int] = []
    for cls_id in sorted(by_class):
        pool = by_class[cls_id]
        k = min(labels_per_class, len(pool))
        sampled.extend(rng.sample(pool, k))

    return sorted(sampled)
