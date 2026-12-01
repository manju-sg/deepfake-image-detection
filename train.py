"""Train a real-vs-AI image classifier with high-resolution transfer learning."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from modeling import build_model
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data_highres"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--backbone", choices=["resnet18", "resnet50", "efficientnet_b0"], default="efficientnet_b0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("highres_model.pt"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_transforms(image_size: int):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    resize_size = int(image_size * 1.14)
    train_transform = transforms.Compose([
        transforms.Resize(resize_size, interpolation=InterpolationMode.BICUBIC, antialias=True),
        transforms.RandomResizedCrop(image_size, scale=(0.78, 1.0), ratio=(0.9, 1.1), interpolation=InterpolationMode.BICUBIC, antialias=True),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(5, interpolation=InterpolationMode.BILINEAR),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize(resize_size, interpolation=InterpolationMode.BICUBIC, antialias=True),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_transform, eval_transform


def run_epoch(model, loader, criterion, device, optimizer=None, fake_index=0):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    labels_seen, predictions_seen, fake_probs_seen = [], [], []
    progress = tqdm(loader, leave=False, desc="train" if training else "eval")
    for images, labels in progress:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
        total_loss += loss.item() * images.size(0)
        labels_seen.extend(labels.detach().cpu().tolist())
        predictions_seen.extend(logits.argmax(dim=1).detach().cpu().tolist())
        fake_probs_seen.extend(torch.softmax(logits, dim=1)[:, fake_index].detach().cpu().tolist())
    real_probs = [1.0 - value for value in fake_probs_seen]
    matrix = confusion_matrix(labels_seen, predictions_seen, labels=[0, 1])
    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(labels_seen, predictions_seen),
        "precision": precision_score(labels_seen, predictions_seen, zero_division=0),
        "recall": recall_score(labels_seen, predictions_seen, zero_division=0),
        "f1": f1_score(labels_seen, predictions_seen, zero_division=0),
        "auc": roc_auc_score(labels_seen, real_probs) if len(set(labels_seen)) == 2 else float("nan"),
        "confusion_matrix": matrix.tolist(),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_transform, eval_transform = build_transforms(args.image_size)
    train_dataset = datasets.ImageFolder(args.data_dir / "train", transform=train_transform)
    val_dataset = datasets.ImageFolder(args.data_dir / "val", transform=eval_transform)
    if train_dataset.classes != val_dataset.classes or set(train_dataset.classes) != {"fake", "real"}:
        raise ValueError("Expected matching train/val folders named exactly fake and real.")
    loader_options = dict(batch_size=args.batch_size, num_workers=args.workers, persistent_workers=args.workers > 0, pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_options)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)
    model = build_model(args.backbone, len(train_dataset.classes)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    fake_index = train_dataset.class_to_idx["fake"]
    best_auc = -float("inf")
    history = []
    print(f"Device: {device}")
    print(f"Backbone: {args.backbone} | Input: {args.image_size}x{args.image_size}")
    print(f"Classes: {train_dataset.class_to_idx}")
    print(f"Training images: {len(train_dataset)} | Validation images: {len(val_dataset)}")
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer, fake_index)
        val_metrics = run_epoch(model, val_loader, criterion, device, fake_index=fake_index)
        scheduler.step()
        record = {"epoch": epoch, "learning_rate": scheduler.get_last_lr()[0], "train": train_metrics, "val": val_metrics}
        history.append(record)
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {train_metrics['loss']:.4f} | val loss {val_metrics['loss']:.4f} | val acc {val_metrics['accuracy']:.4f} | val F1 {val_metrics['f1']:.4f} | val AUC {val_metrics['auc']:.4f}")
        if val_metrics["auc"] > best_auc:
            best_auc = val_metrics["auc"]
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state": model.state_dict(), "class_names": train_dataset.classes, "image_size": args.image_size, "backbone": args.backbone, "best_val_auc": best_auc, "training_args": vars(args), "history": history}, args.output)
            print(f"Saved best model to {args.output}")
    test_path = args.data_dir / "test"
    if test_path.exists():
        test_dataset = datasets.ImageFolder(test_path, transform=eval_transform)
        test_loader = DataLoader(test_dataset, shuffle=False, **loader_options)
        checkpoint = torch.load(args.output, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state"])
        test_metrics = run_epoch(model, test_loader, criterion, device, fake_index=fake_index)
        print(f"Test results | accuracy {test_metrics['accuracy']:.4f} | precision(real) {test_metrics['precision']:.4f} | recall(real) {test_metrics['recall']:.4f} | F1(real) {test_metrics['f1']:.4f} | ROC-AUC(real) {test_metrics['auc']:.4f} | confusion {test_metrics['confusion_matrix']}")
        metrics_path = args.output.with_suffix(".metrics.json")
        metrics_path.write_text(json.dumps({"validation_best_auc": best_auc, "test": test_metrics}, indent=2), encoding="utf-8")
        print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
