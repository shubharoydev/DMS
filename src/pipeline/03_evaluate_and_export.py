"""
Stage 3: Model Evaluation & Deployment Export
---------------------------------------------
1. Optionally evaluates best_dms_yolov8.pt on the test split defined in data.yaml
   and saves precision, recall, mAP50, and mAP50-95 to test_metrics.json.
2. Exports best_dms_yolov8.pt to portable formats (default: ONNX) for deployment.

Usage:
  # Export only (works without raw test images):
  python src/pipeline/03_evaluate_and_export.py --export-only --format onnx

  # Full test evaluation + export (requires local test images referenced by data.yaml):
  python src/pipeline/03_evaluate_and_export.py --data dms_clean/data.yaml --format onnx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent.parent
    parser = argparse.ArgumentParser(description="DMS Stage 3: Evaluation & Model Export")
    parser.add_argument("--model", type=Path, default=project_root / "best_dms_yolov8.pt", help="Trained YOLOv8 .pt file")
    parser.add_argument("--data", type=Path, default=project_root / "data.yaml", help="YOLO data.yaml for test evaluation")
    parser.add_argument("--imgsz", type=int, default=640, help="Evaluation / export image size")
    parser.add_argument("--metrics-out", type=Path, default=project_root / "outputs" / "test_metrics.json", help="Path to write metrics JSON")
    parser.add_argument("--format", type=str, default="onnx", help="Export format (onnx, torchscript, openvino, engine)")
    parser.add_argument("--export-only", action="store_true", help="Skip dataset evaluation and only export the model")
    parser.add_argument("--eval-only", action="store_true", help="Skip export and only run test evaluation")
    args = parser.parse_args()

    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}")

    model = YOLO(str(args.model))

    if not args.export_only:
        print(f"[Stage 3] Evaluating {args.model} on test split ({args.data})...")
        val_res = model.val(data=str(args.data), split="test", imgsz=args.imgsz)
        metrics = {
            "precision": float(val_res.box.mp),
            "recall": float(val_res.box.mr),
            "mAP50": float(val_res.box.map50),
            "mAP50_95": float(val_res.box.map),
        }
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"[Stage 3] Saved test metrics to {args.metrics_out}:")
        print(json.dumps(metrics, indent=2))

    if not args.eval_only:
        print(f"[Stage 3] Exporting {args.model} to {args.format.upper()} (imgsz={args.imgsz})...")
        exported_path = model.export(format=args.format, imgsz=args.imgsz)
        print(f"[Stage 3] Exported model: {exported_path}")


if __name__ == "__main__":
    main()
