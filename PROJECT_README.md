# Driver Monitoring System (DMS) — YOLOv8 Object Detection

A structured, reproducible machine learning pipeline and real-time laptop webcam demonstration for driver attention and vehicle safety monitoring using **YOLOv8n** object detection.

## Detected Classes (5)
| ID | Class | Safety Role |
|---|---|---|
| 0 | `Open Eye` | Confirms driver eye-open attentiveness |
| 1 | `Closed Eye` | Triggers drowsiness alert when sustained (`>= 1.5s`) |
| 2 | `Cigarette` | Flags smoking warning |
| 3 | `Phone` | Triggers phone distraction alert |
| 4 | `Seatbelt` | Checks seatbelt visibility (note: presence != verified fastening) |

## Model Performance (`test_metrics.json`)
- **Precision:** `89.84%`
- **Recall:** `84.45%`
- **mAP@50:** `89.69%`
- **mAP@50-95:** `65.67%`

## Quick Start — Full Web Dashboard (FastAPI + React)
1. **One-click launcher (Windows):**
   Double-click `run_dashboard.bat` and open **http://127.0.0.1:5173** in your browser.
2. **Or run manually in two terminals:**
   - **Backend (FastAPI on port 8000):**
     ```powershell
     .\.venv\Scripts\python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
     ```
   - **Frontend (React + Vite on port 5173):**
     ```powershell
     cd frontend
     npm run dev
     ```

## Quick Start — Standalone OpenCV Webcam Demo
1. **Create & activate environment (Python 3.12):**
   ```powershell
   & "C:\Users\Shreyan Dey\AppData\Local\Programs\Python\Python312\python.exe" -m venv .venv
   .\.venv\Scripts\pip install -r requirements.txt
   ```
2. **Run the webcam demo:**
   ```powershell
   .\.venv\Scripts\python src\webcam_demo.py
   ```
   Or double-click `run_demo.bat`.

### Demo Keyboard Controls
- `Q` / `ESC` — Quit
- `+` / `-` — Increase / decrease confidence threshold live
- `M` — Mute / unmute alert beep
- `S` — Save annotated screenshot to `outputs/screenshots/`
- `R` — Start / stop recording demo video to `outputs/recordings/`

### Optional CLI Flags
```powershell
.\.venv\Scripts\python src\webcam_demo.py --camera 0 --conf 0.35 --drowsy-seconds 1.5 --imgsz 640
```

## Reproducible Pipeline Scripts
1. **Dataset Inspection, Deduplication & Quarantine:** `src/pipeline/01_inspect_and_clean.py`
2. **YOLOv8 Training & Fine-Tuning:** `src/pipeline/02_train.py`
3. **Evaluation & Model Export (ONNX):** `src/pipeline/03_evaluate_and_export.py`
4. **Artifact & Metrics Report (for presentations):** `src/report_summary.py`
