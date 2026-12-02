"""Week 2: Small CNN trained from scratch on EuroSAT."""

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
import torch
from torch import nn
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


class SmallCNN(nn.Module):
    """Lightweight 3-block CNN for 64x64 RGB satellite patches."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def train_and_eval_cnn(
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_classes: int,
    epochs: int,
    device: torch.device,
) -> tuple[float, np.ndarray]:
    """Train a fresh SmallCNN and return validation Macro-F1 and confusion matrix."""
    model = SmallCNN(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for _ in range(epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            preds = model(images.to(device)).argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(labels.numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    cm = confusion_matrix(y_true, y_pred)
    return macro_f1, cm


def run_cnn_experiment(
    epochs: int = 12,
    batch_size: int = 64,
    budgets: list[int | None] = LABEL_BUDGETS,
    progress_cb=None,
    pct_cb=None,
) -> list[dict]:
    """Train and evaluate SmallCNN across label budgets on the validation set."""
    splits = load_splits()
    torch.manual_seed(splits["seed"])
    device = get_device()

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    dataset = load_eurosat(transform=transform)
    classes = splits["classes"]

    val_loader = DataLoader(
        Subset(dataset, splits["val_indices"]),
        batch_size=batch_size,
        shuffle=False,
    )

    results = []
    for idx, budget in enumerate(budgets):
        if pct_cb:
            pct_cb(idx / len(budgets))
        label_name = "All" if budget is None else f"{budget}/class"
        if progress_cb:
            progress_cb(f"Training SmallCNN ({label_name}) on {device}...")

        sub_idx = sample_train_indices(
            splits["train_indices"], dataset.targets, budget, seed=splits["seed"]
        )
        train_loader = DataLoader(
            Subset(dataset, sub_idx),
            batch_size=min(batch_size, len(sub_idx)),
            shuffle=True,
        )

        macro_f1, cm = train_and_eval_cnn(
            train_loader, val_loader, len(classes), epochs, device
        )

        results.append(
            {
                "model": "SmallCNN (Scratch)",
                "budget": label_name,
                "n_train": len(sub_idx),
                "macro_f1": macro_f1,
                "confusion_matrix": cm.tolist(),
                "classes": classes,
            }
        )
        if pct_cb:
            pct_cb((idx + 1) / len(budgets))

    return results


if __name__ == "__main__":
    for res in run_cnn_experiment(progress_cb=print):
        print(
            f"{res['model']} | {res['budget']:<10} | "
            f"n={res['n_train']:<5} | Val Macro-F1: {res['macro_f1']:.4f}"
        )
