"""
Stage 2: Reproducible YOLOv8 Training & Fine-Tuning Pipeline
------------------------------------------------------------
Trains a YOLOv8 object detection model on the 5 DMS classes:
  Open Eye, Closed Eye, Cigarette, Phone, Seatbelt

Matches the fine-tuning configuration recorded in best_dms_yolov8.pt:
  - imgsz: 640
  - batch: 16
  - epochs: 20 (patience: 8)
  - optimizer: AdamW (lr0: 0.0003)

Usage:
  python src/pipeline/02_train.py --data dms_clean/data.yaml --weights yolov8n.pt --name yolov8n_finetuned
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="DMS Stage 2: YOLOv8 Training / Fine-Tuning")
    parser.add_argument("--data", type=Path, default=Path("data.yaml"), help="Path to YOLO data.yaml")
    parser.add_argument("--weights", type=str, default="yolov8n.pt", help="Base weights (e.g. yolov8n.pt or baseline best.pt)")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--patience", type=int, default=8, help="Early stopping patience")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--lr0", type=float, default=0.0003, help="Initial learning rate")
    parser.add_argument("--optimizer", type=str, default="AdamW", help="Optimizer name")
    parser.add_argument("--device", type=str, default="", help="Device ('0', 'cpu', or '' for auto)")
    parser.add_argument("--project", type=Path, default=Path("runs"), help="Output runs directory")
    parser.add_argument("--name", type=str, default="yolov8n_finetuned", help="Run name")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    model = YOLO(args.weights)
    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        patience=args.patience,
        batch=args.batch,
        imgsz=args.imgsz,
        optimizer=args.optimizer,
        lr0=args.lr0,
        device=args.device or None,
        project=str(args.project),
        name=args.name,
        seed=args.seed,
        deterministic=True,
        exist_ok=True,
    )
    print(f"[Stage 2] Training complete. Best weights saved under: {results.save_dir}/weights/best.pt")


if __name__ == "__main__":
    main()
