"""Train Custom CNN and MobileNetV2 locally on ROI-cropped PKLot patches."""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from .dataset import PKLotROIPatchDataset, extract_stratified_roi_patches, get_transforms
from .models import CustomCNN, build_mobilenet_v2, count_parameters


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_model(
    model: nn.Module,
    dataloaders: dict[str, DataLoader],
    dataset_sizes: dict[str, int],
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    num_epochs: int = 15,
    model_label: str = "Model",
) -> tuple[nn.Module, dict]:
    print(f"\n{'=' * 60}")
    print(f"TRAINING: {model_label} | Params: {count_parameters(model):,} | Device: {device}")
    print(f"{'=' * 60}", flush=True)

    start_time = time.time()
    best_wts = copy.deepcopy(model.state_dict())
    best_val_acc = 0.0
    best_epoch = 1

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "valid_loss": [],
        "valid_acc": [],
    }

    for epoch in range(1, num_epochs + 1):
        ep_t0 = time.time()
        row = {}
        for phase in ("train", "valid"):
            model.train() if phase == "train" else model.eval()
            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += int(torch.sum(preds == labels.data).item())

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects / dataset_sizes[phase]
            history[f"{phase}_loss"].append(round(epoch_loss, 6))
            history[f"{phase}_acc"].append(round(epoch_acc, 6))
            row[phase] = (epoch_loss, epoch_acc)

            if phase == "valid" and epoch_acc > best_val_acc:
                best_val_acc = epoch_acc
                best_epoch = epoch
                best_wts = copy.deepcopy(model.state_dict())

        ep_sec = time.time() - ep_t0
        best_tag = " [BEST]" if best_epoch == epoch else ""
        print(
            f"Epoch {epoch:02d}/{num_epochs} ({ep_sec:4.1f}s) | "
            f"TRAIN Loss: {row['train'][0]:.4f} Acc: {row['train'][1]:.4f} | "
            f"VALID Loss: {row['valid'][0]:.4f} Acc: {row['valid'][1]:.4f}{best_tag}",
            flush=True,
        )

    total_time = time.time() - start_time
    print(
        f"Completed {model_label} in {int(total_time // 60)}m {int(total_time % 60)}s "
        f"| Best Valid Acc: {best_val_acc:.4f} (Epoch {best_epoch})",
        flush=True,
    )

    model.load_state_dict(best_wts)
    meta = {
        "history": history,
        "best_val_acc": round(best_val_acc, 6),
        "best_epoch": best_epoch,
        "training_seconds": round(total_time, 2),
        "num_parameters": count_parameters(model),
    }
    return model, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Custom CNN & MobileNetV2 on PKLot ROI patches")
    parser.add_argument("--data-dir", type=Path, required=True, help="Path to extracted PKLot dataset (train/valid/test)")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Directory to cache extracted 64x64 ROI patch npz")
    parser.add_argument("--models-dir", type=Path, default=Path("models"), help="Directory to save .pth checkpoints")
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"), help="Directory to save training logs")
    parser.add_argument("--train-samples", type=int, default=16000, help="Stratified ROI patches for training")
    parser.add_argument("--valid-samples", type=int, default=4000, help="Stratified ROI patches for validation")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(1, (torch.get_num_threads())))
    print(f"Device: {device} | Threads: {torch.get_num_threads()}", flush=True)

    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.outputs_dir.mkdir(parents=True, exist_ok=True)

    cache_train = args.cache_dir / f"train_{args.train_samples}.npz" if args.cache_dir else None
    cache_valid = args.cache_dir / f"valid_{args.valid_samples}.npz" if args.cache_dir else None

    print("Extracting ROI patches from PKLot COCO annotations (train & valid)...", flush=True)
    t_ext = time.time()
    x_train, y_train, _ = extract_stratified_roi_patches(
        args.data_dir / "train", max_samples=args.train_samples, seed=args.seed, cache_path=cache_train
    )
    x_valid, y_valid, _ = extract_stratified_roi_patches(
        args.data_dir / "valid", max_samples=args.valid_samples, seed=args.seed + 1, cache_path=cache_valid
    )
    print(
        f"Extraction finished in {time.time() - t_ext:.1f}s | "
        f"Train: {len(y_train)} (empty={int((y_train == 0).sum())}, occ={int((y_train == 1).sum())}) | "
        f"Valid: {len(y_valid)} (empty={int((y_valid == 0).sum())}, occ={int((y_valid == 1).sum())})",
        flush=True,
    )

    datasets_map = {
        "train": PKLotROIPatchDataset(x_train, y_train, transform=get_transforms("train")),
        "valid": PKLotROIPatchDataset(x_valid, y_valid, transform=get_transforms("valid")),
    }
    dataloaders = {
        "train": DataLoader(datasets_map["train"], batch_size=args.batch_size, shuffle=True, num_workers=0),
        "valid": DataLoader(datasets_map["valid"], batch_size=args.batch_size, shuffle=False, num_workers=0),
    }
    dataset_sizes = {k: len(v) for k, v in datasets_map.items()}

    criterion = nn.CrossEntropyLoss()

    # 1. Custom CNN (Baseline)
    model_cnn = CustomCNN(num_classes=2).to(device)
    optimizer_cnn = optim.Adam(model_cnn.parameters(), lr=0.001)
    model_cnn, meta_cnn = train_one_model(
        model_cnn,
        dataloaders,
        dataset_sizes,
        criterion,
        optimizer_cnn,
        device=device,
        num_epochs=args.epochs,
        model_label="Custom CNN (Baseline)",
    )
    cnn_ckpt = args.models_dir / "best_custom_cnn.pth"
    torch.save(model_cnn.state_dict(), cnn_ckpt)
    print(f"Saved checkpoint: {cnn_ckpt}", flush=True)

    # 2. MobileNetV2 (Transfer Learning)
    model_mob = build_mobilenet_v2(pretrained=True, num_classes=2).to(device)
    optimizer_mob = optim.Adam(model_mob.parameters(), lr=0.0001)
    model_mob, meta_mob = train_one_model(
        model_mob,
        dataloaders,
        dataset_sizes,
        criterion,
        optimizer_mob,
        device=device,
        num_epochs=args.epochs,
        model_label="MobileNetV2 (Transfer Learning)",
    )
    mob_ckpt = args.models_dir / "best_mobilenet_parking.pth"
    torch.save(model_mob.state_dict(), mob_ckpt)
    print(f"Saved checkpoint: {mob_ckpt}", flush=True)

    summary = {
        "config": {
            "dataset": "PKLot Dataset (Kaggle - ammarnassanalhajali/pklot-dataset)",
            "dataset_url": "https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset",
            "img_size": 64,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "train_patches": int(len(y_train)),
            "valid_patches": int(len(y_valid)),
            "train_augmentation": "RandomHorizontalFlip(0.5) + ColorJitter(brightness=0.3, contrast=0.3, saturation=0.15)",
            "device": str(device),
        },
        "custom_cnn": meta_cnn,
        "mobilenetv2": meta_mob,
    }
    hist_path = args.outputs_dir / "training_history.json"
    hist_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nTraining history saved to: {hist_path}", flush=True)


if __name__ == "__main__":
    main()
