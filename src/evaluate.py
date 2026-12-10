"""Independent test-set evaluation and visualization generator for Custom CNN & MobileNetV2."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from .dataset import (
    CATEGORY_TO_LABEL,
    PKLotROIPatchDataset,
    extract_stratified_roi_patches,
    get_transforms,
    load_coco_split_metadata,
)
from .models import CLASS_NAMES, load_trained_model
from .roi_detector import analyze_parking_frame


def evaluate_model(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> dict:
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []
    all_probs: list[float] = []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    y_true = np.array(all_labels, dtype=np.int64)
    y_pred = np.array(all_preds, dtype=np.int64)
    y_prob = np.array(all_probs, dtype=np.float64)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]

    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "total_samples": int(len(y_true)),
        "empty_support": int((y_true == 0).sum()),
        "occupied_support": int((y_true == 1).sum()),
        "total_errors": int(fp + fn),
        "classification_report": classification_report(
            y_true, y_pred, target_names=CLASS_NAMES, digits=4, zero_division=0
        ),
    }
    return {"metrics": metrics, "y_true": y_true, "y_pred": y_pred, "y_prob": y_prob, "cm": cm}


def plot_training_curves(history_json: dict, out_path: Path) -> None:
    h_cnn = history_json["custom_cnn"]["history"]
    h_mob = history_json["mobilenetv2"]["history"]
    epochs = list(range(1, len(h_cnn["train_loss"]) + 1))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=220)
    configs = [
        (0, "Custom CNN", h_cnn),
        (1, "MobileNetV2", h_mob),
    ]
    for row_idx, title, hist in configs:
        ax_loss = axes[row_idx, 0]
        ax_loss.plot(epochs, hist["train_loss"], "-o", markersize=4, label="Train Loss", color="#2563eb")
        ax_loss.plot(epochs, hist["valid_loss"], "--s", markersize=4, label="Val Loss", color="#f97316")
        ax_loss.set_title(f"{title} - Loss Curves", fontweight="bold")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Loss")
        ax_loss.grid(True, linestyle=":", alpha=0.6)
        ax_loss.legend()

        ax_acc = axes[row_idx, 1]
        ax_acc.plot(epochs, [a * 100 for a in hist["train_acc"]], "-o", markersize=4, label="Train Acc (%)", color="#16a34a")
        ax_acc.plot(epochs, [a * 100 for a in hist["valid_acc"]], "--s", markersize=4, label="Val Acc (%)", color="#dc2626")
        ax_acc.set_title(f"{title} - Accuracy Curves", fontweight="bold")
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Accuracy (%)")
        ax_acc.grid(True, linestyle=":", alpha=0.6)
        ax_acc.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, model_name: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.3), dpi=240)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        cbar=True,
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {model_name}", fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_roc_comparison(res_cnn: dict, res_mob: dict, out_path: Path) -> None:
    fpr_c, tpr_c, _ = roc_curve(res_cnn["y_true"], res_cnn["y_prob"])
    fpr_m, tpr_m, _ = roc_curve(res_mob["y_true"], res_mob["y_prob"])
    auc_c = res_cnn["metrics"]["roc_auc"]
    auc_m = res_mob["metrics"]["roc_auc"]

    fig, ax = plt.subplots(figsize=(6.4, 5.0), dpi=240)
    ax.plot(fpr_c, tpr_c, color="#2563eb", lw=2.2, label=f"Custom CNN (AUC = {auc_c:.4f})")
    ax.plot(fpr_m, tpr_m, color="#16a34a", lw=2.2, linestyle="--", label=f"MobileNetV2 (AUC = {auc_m:.4f})")
    ax.plot([0, 1], [0, 1], color="#94a3b8", lw=1.2, linestyle=":")
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Perbandingan Kurva ROC - Custom CNN vs MobileNetV2", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_error_analysis(
    raw_patches: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    model_name: str,
    out_path: Path,
    max_items: int = 8,
) -> None:
    wrong_idx = np.where(y_true != y_pred)[0]
    if len(wrong_idx) == 0:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, f"Tidak ada kesalahan prediksi pada {model_name}", ha="center", va="center")
        ax.axis("off")
        plt.savefig(out_path, dpi=220, bbox_inches="tight")
        plt.close(fig)
        return

    # Mix FP and FN when available
    fp_idx = [i for i in wrong_idx if y_true[i] == 0 and y_pred[i] == 1]
    fn_idx = [i for i in wrong_idx if y_true[i] == 1 and y_pred[i] == 0]
    chosen: list[int] = []
    half = max_items // 2
    chosen.extend(fp_idx[:half])
    chosen.extend(fn_idx[:half])
    for i in wrong_idx:
        if len(chosen) >= max_items:
            break
        if i not in chosen:
            chosen.append(int(i))
    chosen = chosen[:max_items]

    cols = min(4, len(chosen))
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.8, rows * 3.0), dpi=220)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax in axes_flat[len(chosen) :]:
        ax.axis("off")

    for ax, idx in zip(axes_flat, chosen):
        ax.imshow(raw_patches[idx])
        t_lbl = CLASS_NAMES[int(y_true[idx])]
        p_lbl = CLASS_NAMES[int(y_pred[idx])]
        conf = y_prob[idx] if y_pred[idx] == 1 else (1.0 - y_prob[idx])
        err_type = "FP" if (y_true[idx] == 0 and y_pred[idx] == 1) else "FN"
        ax.set_title(f"[{err_type}] True: {t_lbl}\nPred: {p_lbl} ({conf * 100:.1f}%)", color="#b91c1c", fontsize=9.5)
        ax.axis("off")

    fig.suptitle(f"Error Analysis ({model_name}) - Sampel ROI Salah Prediksi", fontweight="bold", y=1.02)
    plt.tight_layout(h_pad=1.6, w_pad=1.0)
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def curate_samples_and_roi_demo(
    test_dir: Path,
    samples_dir: Path,
    best_model: torch.nn.Module,
    best_model_name: str,
    device: torch.device,
    demo_fig_path: Path,
) -> list[dict]:
    """Select 6 diverse full-frame test images (varied occupancy & lighting) for the prototype."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    images_by_id, anns_by_img = load_coco_split_metadata(test_dir)

    candidates = []
    for img_id, anns in anns_by_img.items():
        if len(anns) < 20:
            continue
        n_occ = sum(1 for a in anns if CATEGORY_TO_LABEL[a["category_id"]] == 1)
        occ_ratio = n_occ / len(anns)
        img_info = images_by_id[img_id]
        candidates.append((img_id, img_info, anns, occ_ratio))

    # Pick 6 diverse images spanning occupancy ratios and timestamps/angles
    candidates.sort(key=lambda x: (x[3], x[1]["file_name"]))
    picks_idx = np.linspace(0, len(candidates) - 1, num=min(6, len(candidates)), dtype=int)
    chosen = [candidates[i] for i in picks_idx]

    manifest = []
    demo_panels = []
    for idx, (img_id, img_info, anns, occ_ratio) in enumerate(chosen, start=1):
        src_path = test_dir / img_info["file_name"]
        dst_name = f"sample_{idx:02d}.jpg"
        dst_path = samples_dir / dst_name
        shutil.copy2(src_path, dst_path)

        rois = []
        gt_labels = []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            rois.append([round(x, 1), round(y, 1), round(w, 1), round(h, 1)])
            gt_labels.append(CLASS_NAMES[CATEGORY_TO_LABEL[ann["category_id"]]])

        ts_label = img_info["file_name"][:19].replace("_", " ")
        level = "Sepi" if occ_ratio < 0.35 else ("Sedang" if occ_ratio < 0.70 else "Padat")
        manifest.append(
            {
                "id": f"sample_{idx:02d}",
                "title": f"Kamera PKLot #{idx} — Okupansi {level} ({int(round(occ_ratio * 100))}%)",
                "original_file": img_info["file_name"],
                "file_name": dst_name,
                "timestamp": ts_label,
                "width": img_info["width"],
                "height": img_info["height"],
                "total_slots": len(rois),
                "rois": rois,
                "ground_truth": gt_labels,
            }
        )

        if idx in (3, 5):
            img_pil = Image.open(dst_path).convert("RGB")
            res = analyze_parking_frame(
                best_model,
                img_pil,
                rois,
                device=device,
                ground_truths=gt_labels,
            )
            demo_panels.append((f"Sampel #{idx} ({level}) | Akurasi Slot: {res['gt_accuracy']:.2f}%", res["annotated_image"]))

    (samples_dir / "samples_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Save 2-panel full-frame ROI demo figure for the UAS report
    selected_panels = demo_panels[:2]
    fig, axes = plt.subplots(1, len(selected_panels), figsize=(13, 6.2), dpi=220)
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, (caption, pil_img) in zip(axes_flat, selected_panels):
        ax.imshow(pil_img)
        ax.set_title(caption, fontweight="bold", fontsize=11)
        ax.axis("off")
    fig.suptitle(
        f"Visualisasi Prototipe Deteksi Okupansi ROI Full-Frame ({best_model_name})",
        fontweight="bold",
        fontsize=13,
        y=0.99,
    )
    plt.tight_layout()
    plt.savefig(demo_fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Custom CNN & MobileNetV2 on PKLot test set")
    parser.add_argument("--data-dir", type=Path, required=True, help="Path to extracted PKLot dataset")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Directory for cached test ROI patches")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--samples-dir", type=Path, default=Path("data/samples"))
    parser.add_argument("--test-samples", type=int, default=4000, help="Stratified ROI patches from test split")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vis_dir = args.outputs_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    cache_test = args.cache_dir / f"test_{args.test_samples}.npz" if args.cache_dir else None
    x_test, y_test, _ = extract_stratified_roi_patches(
        args.data_dir / "test", max_samples=args.test_samples, seed=args.seed + 2, cache_path=cache_test
    )
    test_ds = PKLotROIPatchDataset(x_test, y_test, transform=get_transforms("test"))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model_cnn = load_trained_model("custom_cnn", str(args.models_dir / "best_custom_cnn.pth"), device)
    model_mob = load_trained_model("mobilenetv2", str(args.models_dir / "best_mobilenet_parking.pth"), device)

    res_cnn = evaluate_model(model_cnn, test_loader, device)
    res_mob = evaluate_model(model_mob, test_loader, device)

    # Save training curves if training_history.json exists
    hist_path = args.outputs_dir / "training_history.json"
    if hist_path.exists():
        hist_data = json.loads(hist_path.read_text(encoding="utf-8"))
        plot_training_curves(hist_data, vis_dir / "kurva_pelatihan.png")

    plot_confusion_matrix(res_cnn["cm"], "Custom CNN", vis_dir / "confusion_matrix_custom_cnn.png")
    plot_confusion_matrix(res_mob["cm"], "MobileNetV2", vis_dir / "confusion_matrix_mobilenetv2.png")
    plot_roc_comparison(res_cnn, res_mob, vis_dir / "roc_curve_comparison.png")
    plot_error_analysis(
        x_test, res_cnn["y_true"], res_cnn["y_pred"], res_cnn["y_prob"], "Custom CNN", vis_dir / "error_analysis_custom_cnn.png"
    )
    plot_error_analysis(
        x_test, res_mob["y_true"], res_mob["y_pred"], res_mob["y_prob"], "MobileNetV2", vis_dir / "error_analysis_mobilenetv2.png"
    )

    # Choose best model by test F1-Score for the static ROI demo figure
    if res_mob["metrics"]["f1_score"] >= res_cnn["metrics"]["f1_score"]:
        best_model, best_name = model_mob, "MobileNetV2"
    else:
        best_model, best_name = model_cnn, "Custom CNN"

    manifest = curate_samples_and_roi_demo(
        args.data_dir / "test",
        args.samples_dir,
        best_model,
        best_name,
        device,
        vis_dir / "roi_dashboard_demo.png",
    )

    # Evaluate full-frame accuracy across curated samples for both models
    sample_eval = {"custom_cnn": [], "mobilenetv2": []}
    for item in manifest:
        img = Image.open(args.samples_dir / item["file_name"]).convert("RGB")
        for key, mdl in (("custom_cnn", model_cnn), ("mobilenetv2", model_mob)):
            r = analyze_parking_frame(mdl, img, item["rois"], device=device, ground_truths=item["ground_truth"])
            sample_eval[key].append(
                {
                    "sample_id": item["id"],
                    "total_slots": r["total_slots"],
                    "gt_accuracy": r["gt_accuracy"],
                    "inference_ms": r["inference_ms"],
                }
            )

    summary = {
        "test_set": {
            "source_split": "test (1.242 citra full-frame, 70.684 anotasi ROI)",
            "evaluated_roi_patches": int(len(y_test)),
            "empty_patches": int((y_test == 0).sum()),
            "occupied_patches": int((y_test == 1).sum()),
        },
        "custom_cnn": res_cnn["metrics"],
        "mobilenetv2": res_mob["metrics"],
        "best_model": best_name,
        "full_frame_sample_benchmark": sample_eval,
    }
    (args.outputs_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save readable text log
    lines = [
        "=" * 68,
        "EVALUASI INDEPENDEN TEST SET (PKLOT ROI-CROP PATCHES 64x64)",
        "=" * 68,
        f"Total Patch Uji : {len(y_test)} (empty={(y_test == 0).sum()}, occupied={(y_test == 1).sum()})",
        f"Sumber Split    : test/ (1.242 citra full-frame PKLot, 70.684 anotasi ROI)",
        "",
        "=================== Custom CNN EVALUATION ===================",
        f"Accuracy  : {res_cnn['metrics']['accuracy']:.4f} ({res_cnn['metrics']['accuracy'] * 100:.2f}%)",
        f"Precision : {res_cnn['metrics']['precision']:.4f}",
        f"Recall    : {res_cnn['metrics']['recall']:.4f}",
        f"F1-Score  : {res_cnn['metrics']['f1_score']:.4f}",
        f"ROC-AUC   : {res_cnn['metrics']['roc_auc']:.4f}",
        f"CM        : {res_cnn['metrics']['confusion_matrix']}",
        "",
        res_cnn["metrics"]["classification_report"],
        "=================== MobileNetV2 EVALUATION ===================",
        f"Accuracy  : {res_mob['metrics']['accuracy']:.4f} ({res_mob['metrics']['accuracy'] * 100:.2f}%)",
        f"Precision : {res_mob['metrics']['precision']:.4f}",
        f"Recall    : {res_mob['metrics']['recall']:.4f}",
        f"F1-Score  : {res_mob['metrics']['f1_score']:.4f}",
        f"ROC-AUC   : {res_mob['metrics']['roc_auc']:.4f}",
        f"CM        : {res_mob['metrics']['confusion_matrix']}",
        "",
        res_mob["metrics"]["classification_report"],
    ]
    report_txt = "\n".join(lines)
    (args.outputs_dir / "output_evaluasi_test.txt").write_text(report_txt, encoding="utf-8")
    print(report_txt)


if __name__ == "__main__":
    main()
