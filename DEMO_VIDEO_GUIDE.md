# Demo Video Walkthrough (Silent Screen Recording, ~2 Minutes)

Record the screen cleanly without voiceover. Move the cursor steadily and pause **2 to 3 seconds** on each output so viewers can read the bounding boxes and metrics clearly.

---

## Before Recording (OBS or Windows Game Bar `Win + Alt + R`)

1. Open `parking-occupancy-detection/`.
2. Double-click **`run_demo.bat`** (or run `python app.py`) and wait for `http://127.0.0.1:8000` to open in your browser.
3. Maximize the browser window and start screen recording.

---

## Click-by-Click Flow (~2 Minutes, No Audio Needed)

### Step 1: PKLot CCTV Sample Detection (0:00 to 0:35)
1. Hold **2 seconds** on the initial `ROI demo` view showing the CCTV frame with blue ROI boxes.
2. Select **`PKLot Camera #3: Low Occupancy (30%)`** (100 slots) from **Select PKLot frame**.
3. Click **`Run detection`** (or press `R`).
4. Pause **3 seconds** on the annotated result (green/red boxes, **Occupancy rate 30.0%**, **Ground truth match 100.00%**, **Available 70**, **Occupied 30**, inference latency in `ms`).
5. Scroll down to **`64x64 ROI patch inspection`**, click **`Empty`** (pause 2s), click **`Occupied`** (pause 2s), then scroll back up.

### Step 2: Side-by-Side Comparison (0:35 to 1:00)
1. Switch **Select PKLot frame** to **`PKLot Camera #5: High Occupancy (96%)`** (or `#4`).
2. Click **`Compare models`** (or press `C`).
3. Scroll to **`Side-by-side model comparison`** and pause **4 seconds** showing **Custom CNN (Baseline)** next to **MobileNetV2 (Transfer Learning)**.

### Step 3: Custom Upload and Manual ROI Drawing (1:00 to 1:35)
1. Scroll up and switch **Camera image source** to **`Upload ROI`**.
2. Upload any parking lot image (for example `data/samples/sample_04.jpg`).
3. Click and drag across the canvas to draw **4 ROI boxes** (2 empty stalls and 2 occupied stalls).
4. Click **`Run detection`** (or press `R`) and pause **3 seconds** showing live green/red classification on the drawn boxes.

### Step 4: Model Evaluation Tab and Theme Switch (1:35 to 2:00)
1. Click **`Model evaluation`** in the top bar.
2. Pause **3 seconds** on the independent test set metrics table.
3. Scroll slowly past **Training curves**, **Confusion matrices**, **ROC-AUC comparison**, **Error analysis**, and **Full-frame ROI detection** (optionally click one chart to zoom and press `Esc` to close).
4. Optionally click **`Light`** in the top-right corner (pause 2s) to show both themes, then stop recording.
