# Demo Video Recording Guide (2 to 3 Minutes)

This guide walks through recording a concise live demonstration of the **Parking Occupancy Detection (Hybrid ROI + CNN)** prototype using the locally trained PyTorch checkpoints (`best_custom_cnn.pth` and `best_mobilenet_parking.pth`).

---

## Setup Before Recording (OBS or Windows Game Bar `Win + Alt + R`)

1. Open the repository folder `parking-occupancy-detection/`.
2. Double-click **`run_demo.bat`** (or run `python app.py` in a terminal).
3. Your browser opens **`http://127.0.0.1:8000`** automatically.
4. Maximize the browser window so all controls and CCTV bounding boxes are crisp.

---

## Walkthrough Script (~2.5 Minutes)

### 1. Introduction (0:00 to 0:25)
- **Screen**: Main `ROI Demo` workspace.
- **Talking points**:
  > "Hello, this is a live demonstration of the Parking Occupancy Detection system using a Hybrid OpenCV ROI and Deep Learning CNN pipeline trained on the Kaggle PKLot dataset."

### 2. Demo 1: Automatic Detection on PKLot CCTV Samples (0:25 to 1:05)
- **Actions**:
  1. Choose a sample from the **Select PKLot frame** dropdown (blue ROI boxes appear automatically).
  2. Keep **MobileNetV2 (Transfer Learning)** selected and click **Run detection** (or press `R`).
  3. Point out the green (**Empty / Available**) and red (**Occupied**) boxes, the **Occupancy rate** progress bar, **Ground truth match**, and **Inference time (ms)**.
  4. Scroll down to the **64x64 ROI patch inspection** grid and filter by **Empty** or **Occupied**.

### 3. Demo 2: Side-by-Side Comparison (Custom CNN vs MobileNetV2) (1:05 to 1:35)
- **Actions**:
  1. Pick another camera angle or higher-occupancy sample.
  2. Click **Compare models** (or press `C`).
  3. Show both models side by side with slot counts, ground truth accuracy, and latency in milliseconds.

### 4. Demo 3: Custom Photo Upload and Interactive ROI Drawing (1:35 to 2:10)
- **Actions**:
  1. Switch source mode to **Upload ROI**.
  2. Upload any parking lot image (for example from `data/samples/`).
  3. Click and drag directly on the canvas to draw 3 to 5 parking slot ROI boxes (mixing empty and occupied stalls).
  4. Click **Run detection** (`R`) to classify the newly drawn slots live.

### 5. Closing: Model Evaluation Tab and Theme Toggle (2:10 to 2:35)
- **Actions**:
  1. Open the **Model evaluation** tab in the top navigation bar.
  2. Show the independent test metrics table, **Training Curves (15 Epochs)**, **Confusion Matrices**, **ROC-AUC Comparison**, **Error Analysis**, and **Full-Frame ROI Demo** (click any chart to zoom, press `Esc` to close).
  3. Optionally click the top-right theme button to show both Dark and Light control-room modes.
