"""PKLot COCO ROI-Crop Dataset Loader (zero data leakage across train/valid/test splits).

Dataset source:
    https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset

COCO categories in PKLot Roboflow/Kaggle export:
    0: 'spaces' (supercategory - unused)
    1: 'space-empty'    -> binary class 0 ('empty')
    2: 'space-occupied' -> binary class 1 ('occupied')
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CATEGORY_TO_LABEL = {
    1: 0,  # space-empty -> 0 (empty)
    2: 1,  # space-occupied -> 1 (occupied)
}


def get_transforms(split: str, img_size: int = 64) -> transforms.Compose:
    """Return PyTorch transforms. Train includes brightness/contrast jitter for overexposure robustness."""
    if split == "train":
        return transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.30, contrast=0.30, saturation=0.15),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def load_coco_split_metadata(split_dir: Path) -> tuple[dict[int, dict], dict[int, list[dict]]]:
    """Load _annotations.coco.json and group valid slot annotations by image_id."""
    ann_path = split_dir / "_annotations.coco.json"
    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images_by_id = {img["id"]: img for img in coco["images"]}
    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    for ann in coco["annotations"]:
        cat_id = ann.get("category_id")
        if cat_id in CATEGORY_TO_LABEL:
            anns_by_img[ann["image_id"]].append(ann)

    return images_by_id, anns_by_img


def extract_stratified_roi_patches(
    split_dir: Path,
    max_samples: int,
    img_size: int = 64,
    seed: int = 42,
    cache_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Extract balanced, deterministic 64x64 RGB ROI patches from COCO bounding boxes.

    Samples across as many full-frame images as possible to maximize weather,
    lighting, and camera-angle diversity while staying fast on CPU.
    """
    if cache_path is not None and cache_path.exists():
        meta_path = cache_path.with_suffix(".json")
        data = np.load(cache_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else []
        return data["images"], data["labels"], meta

    rng = random.Random(seed)
    images_by_id, anns_by_img = load_coco_split_metadata(split_dir)

    by_class: dict[int, list[tuple[int, dict]]] = {0: [], 1: []}
    for img_id, anns in anns_by_img.items():
        for ann in anns:
            label = CATEGORY_TO_LABEL[ann["category_id"]]
            x, y, w, h = ann["bbox"]
            if w >= 8 and h >= 8:
                by_class[label].append((img_id, ann))

    per_class = max_samples // 2
    selected: list[tuple[int, dict, int]] = []
    for label in (0, 1):
        pool = by_class[label]
        rng.shuffle(pool)
        chosen = pool[: min(per_class, len(pool))]
        selected.extend((img_id, ann, label) for img_id, ann in chosen)

    # Group selected slots by image_id so each image file is opened only once
    selected_by_img: dict[int, list[tuple[dict, int]]] = defaultdict(list)
    for img_id, ann, label in selected:
        selected_by_img[img_id].append((ann, label))

    n_total = len(selected)
    patches = np.empty((n_total, img_size, img_size, 3), dtype=np.uint8)
    labels = np.empty((n_total,), dtype=np.int64)
    metadata: list[dict] = []

    idx = 0
    for img_id, items in selected_by_img.items():
        img_info = images_by_id[img_id]
        img_path = split_dir / img_info["file_name"]
        if not img_path.exists():
            continue
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            im_w, im_h = rgb.size
            for ann, label in items:
                x, y, w, h = ann["bbox"]
                x1 = max(0, int(round(x)))
                y1 = max(0, int(round(y)))
                x2 = min(im_w, int(round(x + w)))
                y2 = min(im_h, int(round(y + h)))
                if x2 <= x1 + 2 or y2 <= y1 + 2:
                    continue
                crop = rgb.crop((x1, y1, x2, y2)).resize((img_size, img_size), Image.BILINEAR)
                patches[idx] = np.asarray(crop, dtype=np.uint8)
                labels[idx] = label
                metadata.append(
                    {
                        "file_name": img_info["file_name"],
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "label": label,
                    }
                )
                idx += 1

    patches = patches[:idx]
    labels = labels[:idx]

    # Deterministic final shuffle of arrays
    perm = np.random.default_rng(seed).permutation(idx)
    patches = patches[perm]
    labels = labels[perm]
    metadata = [metadata[i] for i in perm]

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, images=patches, labels=labels)
        cache_path.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")

    return patches, labels, metadata


class PKLotROIPatchDataset(Dataset):
    """In-memory PyTorch Dataset of cropped 64x64 parking slot ROI patches."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        transform: transforms.Compose | None = None,
    ) -> None:
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        img = self.images[index]
        label = int(self.labels[index])
        if self.transform is not None:
            img = self.transform(img)
        return img, label
