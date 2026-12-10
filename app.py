"""Interactive Web Prototype: Hybrid ROI + CNN Parking Occupancy Detection Dashboard.

Run locally:
    python app.py
Then open http://127.0.0.1:8000 in your browser.
"""

from __future__ import annotations

import base64
import io
import json
import threading
import webbrowser
from pathlib import Path
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image
from pydantic import BaseModel, Field

from src.models import load_trained_model
from src.roi_detector import analyze_parking_frame

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
SAMPLES_DIR = ROOT_DIR / "data" / "samples"
OUTPUTS_DIR = ROOT_DIR / "outputs"
VIS_DIR = OUTPUTS_DIR / "visualizations"
WEB_DIR = ROOT_DIR / "web"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(
    title="Smart Parking Occupancy Detection — Hybrid ROI + CNN",
    description="Prototype dashboard pemantauan okupansi slot parkir berbasis OpenCV ROI dan PyTorch CNN.",
    version="1.0.0",
)

LOADED_MODELS: dict[str, torch.nn.Module] = {}


def get_model(model_type: str) -> torch.nn.Module:
    key = model_type.lower().strip()
    if key in ("custom_cnn", "cnn"):
        canonical = "custom_cnn"
        ckpt = MODELS_DIR / "best_custom_cnn.pth"
    elif key in ("mobilenetv2", "mobilenet"):
        canonical = "mobilenetv2"
        ckpt = MODELS_DIR / "best_mobilenet_parking.pth"
    else:
        raise HTTPException(status_code=400, detail=f"Model tidak dikenal: {model_type}")

    if canonical not in LOADED_MODELS:
        if not ckpt.exists():
            raise HTTPException(
                status_code=503,
                detail=f"File bobot model tidak ditemukan: {ckpt}. Jalankan training terlebih dahulu.",
            )
        LOADED_MODELS[canonical] = load_trained_model(canonical, str(ckpt), DEVICE)
    return LOADED_MODELS[canonical]


def load_samples_manifest() -> list[dict[str, Any]]:
    manifest_path = SAMPLES_DIR / "samples_manifest.json"
    if not manifest_path.exists():
        return []
    return json.loads(manifest_path.read_text(encoding="utf-8"))


class PredictRequest(BaseModel):
    model_type: str = Field(default="custom_cnn", description="custom_cnn atau mobilenetv2")
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)
    sample_id: str | None = Field(default=None)
    image_b64: str | None = Field(default=None, description="Data URL atau raw base64 image")
    rois: list[list[float]] | None = Field(default=None, description="Daftar [x, y, w, h]")
    include_patches: bool = Field(default=True)


class CompareRequest(BaseModel):
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)
    sample_id: str | None = Field(default=None)
    image_b64: str | None = Field(default=None)
    rois: list[list[float]] | None = Field(default=None)


def _resolve_input(
    sample_id: str | None,
    image_b64: str | None,
    rois: list[list[float]] | None,
) -> tuple[Image.Image, list[list[float]], list[str] | None]:
    if sample_id:
        manifest = load_samples_manifest()
        item = next((s for s in manifest if s["id"] == sample_id), None)
        if item is None:
            raise HTTPException(status_code=404, detail=f"Sampel tidak ditemukan: {sample_id}")
        img_path = SAMPLES_DIR / item["file_name"]
        if not img_path.exists():
            raise HTTPException(status_code=404, detail=f"File gambar sampel hilang: {img_path.name}")
        img = Image.open(img_path).convert("RGB")
        use_rois = rois if (rois is not None and len(rois) > 0) else item["rois"]
        gt = item.get("ground_truth") if (rois is None or len(rois) == len(item["rois"])) else None
        return img, use_rois, gt

    if image_b64:
        raw = image_b64.split(",", 1)[-1]
        try:
            img_bytes = base64.b64decode(raw)
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Gambar base64 tidak valid: {exc}") from exc
        if not rois:
            raise HTTPException(
                status_code=400,
                detail="Silakan gambar minimal 1 kotak ROI slot parkir di atas gambar terlebih dahulu.",
            )
        return img, rois, None

    raise HTTPException(status_code=400, detail="Harus menyertakan sample_id atau image_b64.")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = WEB_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/info")
def api_info() -> dict[str, Any]:
    metrics_path = OUTPUTS_DIR / "metrics_summary.json"
    hist_path = OUTPUTS_DIR / "training_history.json"
    vis_files = sorted(p.name for p in VIS_DIR.glob("*.png")) if VIS_DIR.exists() else []
    return {
        "device": str(DEVICE),
        "available_models": {
            "custom_cnn": (MODELS_DIR / "best_custom_cnn.pth").exists(),
            "mobilenetv2": (MODELS_DIR / "best_mobilenet_parking.pth").exists(),
        },
        "samples": load_samples_manifest(),
        "metrics": json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None,
        "training_history": json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else None,
        "visualizations": vis_files,
    }


@app.get("/api/samples/{file_name}")
def get_sample_image(file_name: str) -> FileResponse:
    safe_name = Path(file_name).name
    path = SAMPLES_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample image not found")
    return FileResponse(path)


@app.get("/api/visualizations/{file_name}")
def get_visualization_image(file_name: str) -> FileResponse:
    safe_name = Path(file_name).name
    path = VIS_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Visualization image not found")
    return FileResponse(path)


@app.post("/api/predict")
def api_predict(req: PredictRequest) -> dict[str, Any]:
    img, use_rois, gt = _resolve_input(req.sample_id, req.image_b64, req.rois)
    model = get_model(req.model_type)
    res = analyze_parking_frame(
        model=model,
        image=img,
        slot_coords=use_rois,
        device=DEVICE,
        threshold=req.threshold,
        ground_truths=gt,
        include_patches=req.include_patches,
    )
    res.pop("annotated_image", None)
    res["model_type"] = req.model_type
    res["threshold"] = req.threshold
    return res


@app.post("/api/compare")
def api_compare(req: CompareRequest) -> dict[str, Any]:
    img, use_rois, gt = _resolve_input(req.sample_id, req.image_b64, req.rois)
    out = {}
    for model_key in ("custom_cnn", "mobilenetv2"):
        model = get_model(model_key)
        res = analyze_parking_frame(
            model=model,
            image=img,
            slot_coords=use_rois,
            device=DEVICE,
            threshold=req.threshold,
            ground_truths=gt,
            include_patches=False,
        )
        res.pop("annotated_image", None)
        out[model_key] = res
    return out


def _open_browser_delayed(url: str) -> None:
    import time

    time.sleep(1.5)
    webbrowser.open(url)


if __name__ == "__main__":
    url = "http://127.0.0.1:8000"
    print(f"Menjalankan Smart Parking Occupancy Dashboard di {url} (Device: {DEVICE})")
    threading.Thread(target=_open_browser_delayed, args=(url,), daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
