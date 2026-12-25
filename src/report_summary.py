"""
Generates a concise terminal report of the existing DMS dataset audit,
class distribution, quarantine summary, and YOLOv8 test evaluation metrics.
Useful for project demonstrations and viva presentations.
"""

from __future__ import annotations

import collections
import csv
import json
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent

    print("=" * 64)
    print("  DRIVER MONITORING SYSTEM (DMS) — PROJECT ARTIFACT SUMMARY")
    print("=" * 64)

    # 1. Integrity audit
    audit_path = root / "dms_integrity_audit.csv"
    if audit_path.exists():
        with audit_path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        splits = collections.Counter(r["split"] for r in rows)
        img_err = sum(1 for r in rows if r["image_error"])
        lbl_err = sum(1 for r in rows if r["label_error"])
        print(f"\n[1] Dataset Integrity Audit ({audit_path.name})")
        print(f"    Total audited images : {len(rows):,}")
        print(f"    Splits               : train={splits['train']:,}, valid={splits['valid']:,}, test={splits['test']:,}")
        print(f"    Image / Label errors : {img_err} / {lbl_err}")

    # 2. Duplicates & Quarantine
    dup_path = root / "dms_duplicate_groups.csv"
    quar_path = root / "quarantine_manifest.csv"
    if dup_path.exists() and quar_path.exists():
        with dup_path.open(newline="", encoding="utf-8") as f:
            dup_rows = list(csv.DictReader(f))
        with quar_path.open(newline="", encoding="utf-8") as f:
            quar_rows = list(csv.DictReader(f))
        dup_status = collections.Counter(r["status"] for r in dup_rows)
        quar_splits = collections.Counter(r["split"] for r in quar_rows)
        print(f"\n[2] Deduplication & Quarantine")
        print(f"    Duplicate hash groups: {len(dup_rows)} (conflicts={dup_status['ANNOTATION_CONFLICT']}, identical={dup_status['SAME_ANNOTATION']})")
        print(f"    Quarantined images   : {len(quar_rows)} (train={quar_splits['train']}, valid={quar_splits['valid']}, test={quar_splits['test']})")

    # 3. Bounding box class distribution
    bbox_path = root / "dms_bbox_features.csv"
    if bbox_path.exists():
        with bbox_path.open(newline="", encoding="utf-8") as f:
            bbox_rows = list(csv.DictReader(f))
        cls_counts = collections.Counter(r["class_name"] for r in bbox_rows)
        print(f"\n[3] Bounding Box Distribution ({len(bbox_rows):,} total boxes)")
        for cls_name, count in cls_counts.most_common():
            pct = 100.0 * count / max(len(bbox_rows), 1)
            print(f"    - {cls_name:<12}: {count:>6,} ({pct:5.1f}%)")

    # 4. Test metrics
    metrics_path = root / "test_metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        print(f"\n[4] YOLOv8 Test Evaluation Metrics ({metrics_path.name})")
        print(f"    Precision : {m['precision'] * 100:6.2f}%")
        print(f"    Recall    : {m['recall'] * 100:6.2f}%")
        print(f"    mAP@50    : {m['mAP50'] * 100:6.2f}%")
        print(f"    mAP@50-95 : {m['mAP50_95'] * 100:6.2f}%")

    print("\n" + "=" * 64)


if __name__ == "__main__":
    main()
