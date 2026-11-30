"""Week 1: Download EuroSAT and create a seeded, stratified 60/20/20 split.

Saves train, validation, and locked test indices to ``splits/splits.json``
so the test set remains untouched until final evaluation in Week 4.
"""

from collections import Counter
import json
from pathlib import Path

from sklearn.model_selection import train_test_split
from torchvision.datasets import EuroSAT

SEED = 42
DATA_DIR = Path("data")
SPLITS_PATH = Path("splits/splits.json")


def create_splits(seed: int = SEED) -> dict:
    """Download EuroSAT and partition it into 60/20/20 train/val/test splits."""
    dataset = EuroSAT(root=str(DATA_DIR), download=True)
    indices = list(range(len(dataset)))
    targets = dataset.targets

    # First split: 60% train, 40% temp (val + test)
    train_idx, temp_idx, _, temp_targets = train_test_split(
        indices,
        targets,
        test_size=0.40,
        stratify=targets,
        random_state=seed,
    )

    # Second split: divide the 40% temp evenly into 20% val and 20% test
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        stratify=temp_targets,
        random_state=seed,
    )

    class_counts = {
        dataset.classes[cls_id]: count
        for cls_id, count in sorted(Counter(targets).items())
    }

    return {
        "seed": seed,
        "total_images": len(dataset),
        "classes": dataset.classes,
        "class_counts": class_counts,
        "train_indices": sorted(train_idx),
        "val_indices": sorted(val_idx),
        "test_indices": sorted(test_idx),
    }


def main() -> None:
    splits = create_splits()

    SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SPLITS_PATH.open("w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)

    print(f"Saved locked splits to {SPLITS_PATH}")
    print(f"Total images: {splits['total_images']}")
    print(
        f"Train: {len(splits['train_indices'])} | "
        f"Val: {len(splits['val_indices'])} | "
        f"Test (LOCKED): {len(splits['test_indices'])}"
    )
    print("\nClass distribution:")
    for name, count in splits["class_counts"].items():
        print(f"  {name:<24} {count}")


if __name__ == "__main__":
    main()
