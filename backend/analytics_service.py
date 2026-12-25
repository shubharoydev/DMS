"""
Analytics service that loads real, non-fabricated metrics and dataset audit
statistics directly from the project artifacts on disk.
"""

from __future__ import annotations

import collections
import csv
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _find_optional_file(candidates: List[Path]) -> Optional[Path]:
    for p in candidates:
        if p.exists() and p.is_file():
            return p
    return None


@lru_cache(maxsize=1)
def get_model_analytics() -> Dict[str, Any]:
    metrics_path = PROJECT_ROOT / "test_metrics.json"
    model_path = PROJECT_ROOT / "best_dms_yolov8.pt"

    metrics: Dict[str, float] = {}
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    # Check if real training curves (results.csv) exist anywhere in runs/ or outputs/
    results_csv = _find_optional_file([
        PROJECT_ROOT / "results.csv",
        PROJECT_ROOT / "outputs" / "results.csv",
        *(sorted((PROJECT_ROOT / "runs").glob("**/results.csv")) if (PROJECT_ROOT / "runs").exists() else []),
    ])
    training_curves: Optional[List[Dict[str, Any]]] = None
    if results_csv is not None:
        rows: List[Dict[str, Any]] = []
        with results_csv.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                cleaned = {k.strip(): v.strip() for k, v in row.items() if k}
                rows.append(cleaned)
        training_curves = rows

    # Check if real confusion_matrix.png exists
    cm_image = _find_optional_file([
        PROJECT_ROOT / "confusion_matrix.png",
        PROJECT_ROOT / "confusion_matrix_normalized.png",
        PROJECT_ROOT / "outputs" / "confusion_matrix.png",
        *(sorted((PROJECT_ROOT / "runs").glob("**/confusion_matrix*.png")) if (PROJECT_ROOT / "runs").exists() else []),
    ])

    return {
        "metrics": {
            "precision": metrics.get("precision"),
            "recall": metrics.get("recall"),
            "mAP50": metrics.get("mAP50"),
            "mAP50_95": metrics.get("mAP50_95"),
        },
        "model_info": {
            "file_name": model_path.name,
            "file_size_mb": round(os.path.getsize(model_path) / (1024 * 1024), 2) if model_path.exists() else None,
            "architecture": "YOLOv8n (DetectionModel)",
            "run_name": "yolov8n_finetuned",
            "input_size": 640,
            "epochs": 20,
            "patience": 8,
            "batch_size": 16,
            "optimizer": "AdamW",
            "lr0": 0.0003,
            "classes": ["Open Eye", "Closed Eye", "Cigarette", "Phone", "Seatbelt"],
            "separate_yawn_model": (PROJECT_ROOT / "yawn_classifier.keras").exists(),
        },
        "training_curves_available": training_curves is not None,
        "training_curves": training_curves,
        "confusion_matrix_available": cm_image is not None,
        "confusion_matrix_url": "/api/metrics/confusion-matrix" if cm_image is not None else None,
        "confusion_matrix_path": str(cm_image) if cm_image is not None else None,
    }


@lru_cache(maxsize=1)
def get_dataset_analytics() -> Dict[str, Any]:
    audit_path = PROJECT_ROOT / "dms_integrity_audit.csv"
    bbox_path = PROJECT_ROOT / "dms_bbox_features.csv"
    dup_path = PROJECT_ROOT / "dms_duplicate_groups.csv"
    quar_path = PROJECT_ROOT / "quarantine_manifest.csv"

    # 1. Integrity audit & image splits
    total_images = 0
    image_splits: collections.Counter[str] = collections.Counter()
    image_errors = 0
    label_errors = 0
    resolutions: collections.Counter[str] = collections.Counter()

    if audit_path.exists():
        with audit_path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                total_images += 1
                image_splits[r["split"]] += 1
                if r.get("image_error"):
                    image_errors += 1
                if r.get("label_error"):
                    label_errors += 1
                w, h = r.get("width", ""), r.get("height", "")
                if w and h:
                    resolutions[f"{w}x{h}"] += 1

    # 2. Bounding boxes & class distribution
    total_boxes = 0
    class_counts: collections.Counter[str] = collections.Counter()
    box_splits: collections.Counter[str] = collections.Counter()
    class_area_sum: collections.defaultdict[str, float] = collections.defaultdict(float)

    if bbox_path.exists():
        with bbox_path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                total_boxes += 1
                cls = r["class_name"]
                class_counts[cls] += 1
                box_splits[r["split"]] += 1
                try:
                    class_area_sum[cls] += float(r["box_area_norm"])
                except (KeyError, ValueError):
                    pass

    class_distribution = [
        {
            "class_name": cls,
            "count": count,
            "percentage": round(100.0 * count / max(total_boxes, 1), 2),
            "avg_area_pct": round(100.0 * class_area_sum[cls] / max(count, 1), 3),
        }
        for cls, count in class_counts.most_common()
    ]

    split_order = ["train", "valid", "test"]
    split_distribution = [
        {
            "split": sp,
            "images": image_splits[sp],
            "image_pct": round(100.0 * image_splits[sp] / max(total_images, 1), 2),
            "boxes": box_splits[sp],
        }
        for sp in split_order
    ]

    # 3. Duplicate groups
    dup_groups_total = 0
    dup_status: collections.Counter[str] = collections.Counter()
    if dup_path.exists():
        with dup_path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                dup_groups_total += 1
                dup_status[r["status"]] += 1

    # 4. Quarantine manifest
    quarantined_total = 0
    quar_splits: collections.Counter[str] = collections.Counter()
    quar_reasons: collections.Counter[str] = collections.Counter()
    if quar_path.exists():
        with quar_path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                quarantined_total += 1
                quar_splits[r["split"]] += 1
                quar_reasons[r["quarantine_reason"]] += 1

    return {
        "integrity": {
            "total_images": total_images,
            "total_boxes": total_boxes,
            "image_errors": image_errors,
            "label_errors": label_errors,
            "clean_images_retained": max(0, total_images - quarantined_total),
            "top_resolutions": [
                {"resolution": res, "count": cnt}
                for res, cnt in resolutions.most_common(6)
            ],
        },
        "class_distribution": class_distribution,
        "split_distribution": split_distribution,
        "duplicates": {
            "total_groups": dup_groups_total,
            "annotation_conflicts": dup_status["ANNOTATION_CONFLICT"],
            "same_annotation": dup_status["SAME_ANNOTATION"],
        },
        "quarantine": {
            "total_quarantined": quarantined_total,
            "by_split": [
                {"split": sp, "count": quar_splits[sp]}
                for sp in split_order
            ],
            "reasons": dict(quar_reasons),
        },
    }
