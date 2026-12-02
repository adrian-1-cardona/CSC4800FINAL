"""Week 4: Final locked test-set evaluation, stress testing, and failure gallery."""

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

from src.baseline_cnn import SmallCNN, get_device
from src.baseline_logreg import extract_rgb_histogram
from src.data_utils import load_eurosat, load_splits


def apply_degradation(image: Image.Image, condition: str) -> Image.Image:
    """Apply a simulated atmospheric degradation to a PIL image."""
    if condition == "Clean":
        return image
    if condition == "Haze":
        haze_layer = Image.new("RGB", image.size, (220, 220, 220))
        return Image.blend(image.convert("RGB"), haze_layer, alpha=0.45)
    if condition == "Blur":
        return image.filter(ImageFilter.GaussianBlur(radius=2.0))
    if condition == "Brightness":
        return ImageEnhance.Brightness(image).enhance(0.45)
    raise ValueError(f"Unknown condition: {condition}")


class DegradedSubset(Dataset):
    """Dataset wrapper that applies a degradation and transform on the fly."""

    def __init__(self, base_dataset, indices: list[int], condition: str, transform):
        self.base_dataset = base_dataset
        self.indices = indices
        self.condition = condition
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, pos: int):
        img, label = self.base_dataset[self.indices[pos]]
        img = apply_degradation(img, self.condition)
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def run_week4_evaluation(
    conditions: tuple[str, ...] = ("Clean", "Haze", "Blur", "Brightness"),
    cnn_epochs: int = 12,
    batch_size: int = 64,
    progress_cb=None,
    pct_cb=None,
) -> tuple[list[dict], list[dict]]:
    """Evaluate LogReg, SmallCNN, and DINOv2 on the locked test set under degradations.

    Returns ``(results, failure_gallery)`` where ``failure_gallery`` has up to 12
    misclassified test patches.
    """
    splits = load_splits()
    seed = splits["seed"]
    classes = splits["classes"]
    train_idx = splits["train_indices"]
    test_idx = splits["test_indices"]

    raw_dataset = load_eurosat(transform=None)
    targets = raw_dataset.targets
    train_y = np.array([targets[i] for i in train_idx])
    test_y = np.array([targets[i] for i in test_idx])

    results: list[dict] = []
    failure_gallery: list[dict] = []

    # 1. Logistic Regression (RGB Histograms)
    if progress_cb:
        progress_cb("Week 4: Training LogReg on full train set...")
    if pct_cb:
        pct_cb(0.02)
    train_x_lr = np.stack([extract_rgb_histogram(raw_dataset[i][0]) for i in train_idx])
    scaler_lr = StandardScaler()
    clf_lr = LogisticRegression(max_iter=1000, random_state=seed)
    clf_lr.fit(scaler_lr.fit_transform(train_x_lr), train_y)
    if pct_cb:
        pct_cb(0.12)

    for i, cond in enumerate(conditions):
        if progress_cb:
            progress_cb(f"Week 4: Testing LogReg ({cond})...")
        test_x_lr = np.stack(
            [extract_rgb_histogram(apply_degradation(raw_dataset[i][0], cond)) for i in test_idx]
        )
        preds = clf_lr.predict(scaler_lr.transform(test_x_lr))
        results.append(
            {
                "model": "LogReg (RGB Hist)",
                "budget": f"Test ({cond})",
                "n_train": len(train_idx),
                "macro_f1": float(f1_score(test_y, preds, average="macro")),
                "confusion_matrix": confusion_matrix(test_y, preds).tolist(),
                "classes": classes,
            }
        )
        if pct_cb:
            pct_cb(0.12 + 0.10 * (i + 1) / len(conditions))

    # 2. SmallCNN (Scratch)
    device = get_device()
    torch.manual_seed(seed)
    cnn_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    if progress_cb:
        progress_cb(f"Week 4: Training SmallCNN on {device}...")
    cnn_model = SmallCNN(num_classes=len(classes)).to(device)
    cnn_loader = DataLoader(
        Subset(load_eurosat(transform=cnn_tf), train_idx),
        batch_size=batch_size,
        shuffle=True,
    )
    opt = torch.optim.Adam(cnn_model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    for epoch in range(cnn_epochs):
        cnn_model.train()
        for imgs, lbls in cnn_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            opt.zero_grad()
            loss_fn(cnn_model(imgs), lbls).backward()
            opt.step()
        if pct_cb:
            pct_cb(0.22 + 0.25 * (epoch + 1) / cnn_epochs)

    cnn_model.eval()
    for i, cond in enumerate(conditions):
        if progress_cb:
            progress_cb(f"Week 4: Testing SmallCNN ({cond})...")
        test_loader = DataLoader(
            DegradedSubset(raw_dataset, test_idx, cond, cnn_tf),
            batch_size=batch_size,
            shuffle=False,
        )
        preds_list = []
        with torch.no_grad():
            for imgs, _ in test_loader:
                preds_list.append(cnn_model(imgs.to(device)).argmax(dim=1).cpu().numpy())
        preds = np.concatenate(preds_list)
        results.append(
            {
                "model": "SmallCNN (Scratch)",
                "budget": f"Test ({cond})",
                "n_train": len(train_idx),
                "macro_f1": float(f1_score(test_y, preds, average="macro")),
                "confusion_matrix": confusion_matrix(test_y, preds).tolist(),
                "classes": classes,
            }
        )
        if pct_cb:
            pct_cb(0.47 + 0.10 * (i + 1) / len(conditions))

    # 3. DINOv2 (Linear Probe)
    if progress_cb:
        progress_cb(f"Week 4: Loading DINOv2 (vits14) on {device}...")
    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device)
    backbone.eval()
    dino_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    if progress_cb:
        progress_cb("Week 4: Extracting DINOv2 train embeddings...")
    if pct_cb:
        pct_cb(0.60)
    train_dino_loader = DataLoader(
        Subset(load_eurosat(transform=dino_tf), train_idx),
        batch_size=batch_size,
        shuffle=False,
    )
    train_embs = []
    with torch.no_grad():
        for imgs, _ in train_dino_loader:
            train_embs.append(backbone(imgs.to(device)).cpu().numpy())
    train_x_dino = np.concatenate(train_embs)

    scaler_dino = StandardScaler()
    clf_dino = LogisticRegression(max_iter=1000, random_state=seed)
    clf_dino.fit(scaler_dino.fit_transform(train_x_dino), train_y)
    if pct_cb:
        pct_cb(0.78)

    for i, cond in enumerate(conditions):
        if progress_cb:
            progress_cb(f"Week 4: Testing DINOv2 ({cond})...")
        test_loader = DataLoader(
            DegradedSubset(raw_dataset, test_idx, cond, dino_tf),
            batch_size=batch_size,
            shuffle=False,
        )
        test_embs = []
        with torch.no_grad():
            for imgs, _ in test_loader:
                test_embs.append(backbone(imgs.to(device)).cpu().numpy())
        preds = clf_dino.predict(scaler_dino.transform(np.concatenate(test_embs)))
        results.append(
            {
                "model": "DINOv2 (vits14)",
                "budget": f"Test ({cond})",
                "n_train": len(train_idx),
                "macro_f1": float(f1_score(test_y, preds, average="macro")),
                "confusion_matrix": confusion_matrix(test_y, preds).tolist(),
                "classes": classes,
            }
        )
        if pct_cb:
            pct_cb(0.78 + 0.22 * (i + 1) / len(conditions))

        # Collect up to 12 misclassified patches for the failure gallery
        if len(failure_gallery) < 12:
            wrong_positions = np.where(preds != test_y)[0]
            for pos in wrong_positions[: 12 - len(failure_gallery)]:
                img = apply_degradation(raw_dataset[test_idx[pos]][0], cond)
                failure_gallery.append(
                    {
                        "image": img,
                        "true": classes[int(test_y[pos])],
                        "pred": classes[int(preds[pos])],
                        "condition": cond,
                        "model": "DINOv2",
                    }
                )

    return results, failure_gallery


if __name__ == "__main__":
    res_list, gallery = run_week4_evaluation(progress_cb=print)
    for r in res_list:
        print(f"{r['model']:<20} | {r['budget']:<18} | Test Macro-F1: {r['macro_f1']:.4f}")
    print(f"Collected {len(gallery)} failure gallery images.")
