"""Week 3: Pretrained DINOv2 foundation model with a linear probe."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from src.data_utils import (
    LABEL_BUDGETS,
    load_eurosat,
    load_splits,
    sample_train_indices,
)


def get_device() -> torch.device:
    """Select Apple Silicon MPS if available, otherwise CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def extract_embeddings(
    model: torch.nn.Module,
    dataset,
    indices: list[int],
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract frozen DINOv2 feature embeddings for the given dataset indices."""
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False)
    features, labels = [], []

    model.eval()
    with torch.no_grad():
        for images, targets in loader:
            emb = model(images.to(device)).cpu().numpy()
            features.append(emb)
            labels.append(targets.numpy())

    return np.concatenate(features), np.concatenate(labels)


def run_dinov2_experiment(
    batch_size: int = 64,
    budgets: list[int | None] = LABEL_BUDGETS,
    progress_cb=None,
    pct_cb=None,
) -> list[dict]:
    """Extract DINOv2 embeddings once and evaluate linear probes across budgets."""
    splits = load_splits()
    device = get_device()
    classes = splits["classes"]

    if progress_cb:
        progress_cb(f"Loading pretrained DINOv2 (vits14) on {device}...")
    if pct_cb:
        pct_cb(0.05)

    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    backbone.to(device)

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    dataset = load_eurosat(transform=transform)

    train_idx_all = splits["train_indices"]
    val_idx = splits["val_indices"]

    if progress_cb:
        progress_cb("Extracting DINOv2 embeddings for validation set...")
    if pct_cb:
        pct_cb(0.15)
    val_x, val_y = extract_embeddings(backbone, dataset, val_idx, batch_size, device)

    if progress_cb:
        progress_cb("Extracting DINOv2 embeddings for training set...")
    if pct_cb:
        pct_cb(0.35)
    train_x_all, train_y_all = extract_embeddings(
        backbone, dataset, train_idx_all, batch_size, device
    )
    if pct_cb:
        pct_cb(0.85)
    train_pos = {idx: pos for pos, idx in enumerate(train_idx_all)}

    results = []
    for idx, budget in enumerate(budgets):
        label_name = "All" if budget is None else f"{budget}/class"
        if progress_cb:
            progress_cb(f"Training DINOv2 linear probe ({label_name})...")

        sub_idx = sample_train_indices(
            train_idx_all, dataset.targets, budget, seed=splits["seed"]
        )
        rows = [train_pos[i] for i in sub_idx]
        train_x = train_x_all[rows]
        train_y = train_y_all[rows]

        scaler = StandardScaler()
        train_x_scaled = scaler.fit_transform(train_x)
        val_x_scaled = scaler.transform(val_x)

        clf = LogisticRegression(max_iter=1000, random_state=splits["seed"])
        clf.fit(train_x_scaled, train_y)
        preds = clf.predict(val_x_scaled)

        macro_f1 = float(f1_score(val_y, preds, average="macro"))
        cm = confusion_matrix(val_y, preds)

        results.append(
            {
                "model": "DINOv2 (vits14)",
                "budget": label_name,
                "n_train": len(sub_idx),
                "macro_f1": macro_f1,
                "confusion_matrix": cm.tolist(),
                "classes": classes,
            }
        )
        if pct_cb:
            pct_cb(0.85 + 0.15 * (idx + 1) / len(budgets))

    return results


if __name__ == "__main__":
    for res in run_dinov2_experiment(progress_cb=print):
        print(
            f"{res['model']} | {res['budget']:<10} | "
            f"n={res['n_train']:<5} | Val Macro-F1: {res['macro_f1']:.4f}"
        )
