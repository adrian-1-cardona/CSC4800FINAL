"""Week 2: RGB color-histogram Logistic Regression baseline."""

from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

from src.data_utils import (
    LABEL_BUDGETS,
    load_eurosat,
    load_splits,
    sample_train_indices,
)


def extract_rgb_histogram(image, bins: int = 16) -> np.ndarray:
    """Compute a normalized concatenated RGB color histogram for a PIL image."""
    arr = np.asarray(image, dtype=np.float32)
    hist_parts = []
    for channel in range(3):
        hist, _ = np.histogram(arr[:, :, channel], bins=bins, range=(0, 256))
        hist = hist.astype(np.float32)
        total = hist.sum()
        if total > 0:
            hist /= total
        hist_parts.append(hist)
    return np.concatenate(hist_parts)


def run_logreg_experiment(
    bins: int = 16,
    budgets: list[int | None] = LABEL_BUDGETS,
    progress_cb=None,
    pct_cb=None,
) -> list[dict]:
    """Train and evaluate Logistic Regression across label budgets on val set."""
    splits = load_splits()
    dataset = load_eurosat()
    targets = dataset.targets
    classes = splits["classes"]

    if progress_cb:
        progress_cb("Extracting RGB histograms for train/val images...")
    if pct_cb:
        pct_cb(0.05)

    train_idx_all = splits["train_indices"]
    val_idx = splits["val_indices"]

    # Precompute features once for speed
    val_x = np.stack([extract_rgb_histogram(dataset[i][0], bins) for i in val_idx])
    val_y = np.array([targets[i] for i in val_idx])
    if pct_cb:
        pct_cb(0.30)

    train_features = {
        i: extract_rgb_histogram(dataset[i][0], bins) for i in train_idx_all
    }
    if pct_cb:
        pct_cb(0.65)

    results = []
    for idx, budget in enumerate(budgets):
        label_name = "All" if budget is None else f"{budget}/class"
        if progress_cb:
            progress_cb(f"Training Logistic Regression ({label_name})...")

        sub_idx = sample_train_indices(
            train_idx_all, targets, budget, seed=splits["seed"]
        )
        train_x = np.stack([train_features[i] for i in sub_idx])
        train_y = np.array([targets[i] for i in sub_idx])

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
                "model": "LogReg (RGB Hist)",
                "budget": label_name,
                "n_train": len(sub_idx),
                "macro_f1": macro_f1,
                "confusion_matrix": cm.tolist(),
                "classes": classes,
            }
        )
        if pct_cb:
            pct_cb(0.65 + 0.35 * (idx + 1) / len(budgets))

    return results


if __name__ == "__main__":
    for res in run_logreg_experiment(progress_cb=print):
        print(
            f"{res['model']} | {res['budget']:<10} | "
            f"n={res['n_train']:<5} | Val Macro-F1: {res['macro_f1']:.4f}"
        )
