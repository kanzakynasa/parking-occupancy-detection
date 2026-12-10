"""Hybrid OpenCV ROI extraction and PyTorch CNN batch inference for parking slots."""

from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from .models import CLASS_NAMES

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_inference_transform(img_size: int = 64) -> transforms.Compose:
    """Standard 64x64 resize + ImageNet normalization matching training."""
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


@dataclass
class SlotPrediction:
    slot_id: int
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    label: str
    confidence: float
    prob_occupied: float
    patch_b64: str | None = None
    ground_truth: str | None = None


def _pil_to_base64_jpeg(img: Image.Image, quality: int = 88) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def analyze_parking_frame(
    model: torch.nn.Module,
    image: Image.Image,
    slot_coords: Sequence[Sequence[float]],
    device: torch.device,
    threshold: float = 0.5,
    ground_truths: Sequence[str | None] | None = None,
    include_patches: bool = False,
    img_size: int = 64,
) -> dict:
    """Crop every ROI slot [x, y, w, h], run batch CNN inference, and annotate frame via OpenCV."""
    t0 = time.perf_counter()
    rgb_image = image.convert("RGB")
    img_w, img_h = rgb_image.size
    draw_img = np.array(rgb_image)
    transform = get_inference_transform(img_size)

    valid_boxes: list[tuple[int, int, int, int]] = []
    tensors: list[torch.Tensor] = []
    patches: list[Image.Image] = []
    gt_list: list[str | None] = []

    for idx, box in enumerate(slot_coords):
        x, y, w, h = [int(round(v)) for v in box[:4]]
        x1 = max(0, min(x, img_w - 1))
        y1 = max(0, min(y, img_h - 1))
        x2 = max(x1 + 1, min(x + w, img_w))
        y2 = max(y1 + 1, min(y + h, img_h))
        bw, bh = x2 - x1, y2 - y1
        if bw < 2 or bh < 2:
            continue

        patch = rgb_image.crop((x1, y1, x2, y2))
        valid_boxes.append((x1, y1, bw, bh))
        tensors.append(transform(patch))
        if include_patches:
            patches.append(patch.resize((64, 64), Image.BILINEAR))
        gt = ground_truths[idx] if (ground_truths and idx < len(ground_truths)) else None
        gt_list.append(gt)

    slots_out: list[dict] = []
    empty_count = 0
    occupied_count = 0
    correct_vs_gt = 0
    gt_total = 0

    if tensors:
        batch = torch.stack(tensors, dim=0).to(device)
        model.eval()
        with torch.no_grad():
            logits = model(batch)
            probs = torch.softmax(logits, dim=1).cpu().numpy()

        for i, ((x, y, w, h), prob_vec) in enumerate(zip(valid_boxes, probs)):
            prob_empty = float(prob_vec[0])
            prob_occ = float(prob_vec[1])
            pred_idx = 1 if prob_occ >= threshold else 0
            label = CLASS_NAMES[pred_idx]
            conf = prob_occ if pred_idx == 1 else prob_empty

            if label == "empty":
                color = (34, 197, 94)  # Emerald green (RGB)
                empty_count += 1
            else:
                color = (239, 68, 68)  # Red (RGB)
                occupied_count += 1

            # Draw semi-transparent fill + crisp bounding box + slot badge
            overlay = draw_img.copy()
            cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
            cv2.addWeighted(overlay, 0.22, draw_img, 0.78, 0, draw_img)
            cv2.rectangle(draw_img, (x, y), (x + w, y + h), color, 2)

            badge_text = f"#{i + 1}"
            cv2.putText(
                draw_img,
                badge_text,
                (x + 2, max(12, y + 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            gt = gt_list[i]
            is_match = None
            if gt is not None:
                gt_total += 1
                is_match = gt.lower() == label.lower()
                if is_match:
                    correct_vs_gt += 1

            slots_out.append(
                {
                    "slot_id": i + 1,
                    "bbox": [x, y, w, h],
                    "label": label,
                    "confidence": round(conf, 4),
                    "prob_occupied": round(prob_occ, 4),
                    "ground_truth": gt,
                    "is_match": is_match,
                    "patch_b64": _pil_to_base64_jpeg(patches[i]) if include_patches else None,
                }
            )

    total_slots = len(slots_out)
    occupancy_rate = round((occupied_count / total_slots) * 100.0, 1) if total_slots > 0 else 0.0
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Top status banner on OpenCV output image
    banner_h = 34
    banner = np.zeros((banner_h, draw_img.shape[1], 3), dtype=np.uint8)
    banner[:] = (15, 23, 42)
    status_text = (
        f"PARKING STATUS | Tersedia (Empty): {empty_count} | "
        f"Terisi (Occupied): {occupied_count} | Total: {total_slots} ({occupancy_rate:.1f}% Terisi)"
    )
    cv2.putText(
        banner,
        status_text,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (248, 250, 252),
        1,
        cv2.LINE_AA,
    )
    annotated_full = np.vstack([banner, draw_img])
    annotated_pil = Image.fromarray(annotated_full)

    return {
        "total_slots": total_slots,
        "empty_count": empty_count,
        "occupied_count": occupied_count,
        "occupancy_rate": occupancy_rate,
        "inference_ms": elapsed_ms,
        "gt_accuracy": round((correct_vs_gt / gt_total) * 100.0, 2) if gt_total > 0 else None,
        "gt_correct": correct_vs_gt if gt_total > 0 else None,
        "gt_total": gt_total if gt_total > 0 else None,
        "slots": slots_out,
        "annotated_image": annotated_pil,
        "annotated_image_b64": _pil_to_base64_jpeg(annotated_pil, quality=92),
    }


def simulate_parking_dashboard(
    model: torch.nn.Module,
    full_frame_path: str,
    slot_coords: Sequence[Sequence[float]],
    device: torch.device | None = None,
    save_path: str | None = None,
    show: bool = False,
) -> dict:
    """Backward-compatible wrapper matching the notebook/report function name."""
    import matplotlib.pyplot as plt

    if device is None:
        device = next(model.parameters()).device
    img = Image.open(full_frame_path).convert("RGB")
    result = analyze_parking_frame(model, img, slot_coords, device=device)

    if save_path or show:
        plt.figure(figsize=(10, 6))
        plt.imshow(result["annotated_image"])
        plt.axis("off")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=220, bbox_inches="tight")
        if show:
            plt.show()
        plt.close()

    return result
