"""
Stage 1: Raw Dataset Inspection, Integrity Audit, Deduplication & Quarantine
----------------------------------------------------------------------------
Reproduces the exact audit and cleaning artifacts used in the DMS pipeline:
  - dms_integrity_audit.csv
  - dms_duplicate_groups.csv
  - quarantine_manifest.csv
  - dms_bbox_features.csv
  - Cleaned YOLO dataset directory + updated data.yaml

Usage:
  python src/pipeline/01_inspect_and_clean.py --raw-dir /path/to/raw_yolo_dataset --out-dir ./dms_clean
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import yaml

CLASS_NAMES = ["Open Eye", "Closed Eye", "Cigarette", "Phone", "Seatbelt"]
SPLITS = ["train", "valid", "test"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_yolo_label(label_path: Path) -> Tuple[List[Tuple[int, float, float, float, float]], str]:
    if not label_path.exists():
        return [], "missing_label"
    boxes: List[Tuple[int, float, float, float, float]] = []
    try:
        for idx, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                return [], f"malformed_line_{idx}"
            cls_id = int(parts[0])
            xc, yc, w, h = map(float, parts[1:])
            if not (0 <= cls_id < len(CLASS_NAMES)):
                return [], f"invalid_class_{cls_id}"
            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                return [], f"out_of_bounds_line_{idx}"
            boxes.append((cls_id, round(xc, 6), round(yc, 6), round(w, 6), round(h, 6)))
    except Exception as exc:
        return [], f"parse_error:{exc}"
    boxes.sort()
    return boxes, ""


def inspect_and_clean(raw_dir: Path, out_dir: Path, artifacts_dir: Path) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    audit_rows: List[Dict[str, object]] = []
    bbox_rows: List[Dict[str, object]] = []
    hash_groups: Dict[str, List[Dict[str, object]]] = defaultdict(list)

    for split in SPLITS:
        img_dir = raw_dir / split / "images"
        lbl_dir = raw_dir / split / "labels"
        if not img_dir.exists():
            print(f"[Stage 1] Skipping missing split: {img_dir}")
            continue

        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"

            img_err = ""
            width = height = 0
            img = cv2.imread(str(img_path))
            if img is None:
                img_err = "unreadable_image"
            else:
                height, width = img.shape[:2]

            boxes, lbl_err = parse_yolo_label(lbl_path)
            digest = sha256_file(img_path)
            sig = str(tuple(boxes))

            row = {
                "split": split,
                "image_name": img_path.name,
                "image_path": str(img_path),
                "label_path": str(lbl_path),
                "sha256": digest,
                "annotation_signature": sig,
                "width": width,
                "height": height,
                "image_error": img_err,
                "label_error": lbl_err,
            }
            audit_rows.append(row)
            hash_groups[digest].append(row)

            if not img_err and not lbl_err:
                for cls_id, xc, yc, w, h in boxes:
                    bbox_rows.append({
                        "split": split,
                        "class_id": cls_id,
                        "class_name": CLASS_NAMES[cls_id],
                        "x_center_norm": xc,
                        "y_center_norm": yc,
                        "width_norm": w,
                        "height_norm": h,
                        "box_area_norm": w * h,
                        "box_aspect_ratio": w / max(h, 1e-9),
                    })

    # Detect duplicate groups and quarantine conflicting annotations
    dup_rows: List[Dict[str, object]] = []
    quarantine_rows: List[Dict[str, object]] = []
    quarantined_paths: set[str] = set()

    for digest, group in sorted(hash_groups.items()):
        if len(group) < 2:
            continue
        sigs = {r["annotation_signature"] for r in group}
        status = "SAME_ANNOTATION" if len(sigs) == 1 else "ANNOTATION_CONFLICT"
        splits_str = ",".join(sorted({str(r["split"]) for r in group}))
        files_str = " | ".join(str(r["image_name"]) for r in group)
        dup_rows.append({
            "sha256": digest,
            "copies": len(group),
            "splits": splits_str,
            "status": status,
            "files": files_str,
        })
        if status == "ANNOTATION_CONFLICT":
            for r in group:
                q_row = dict(r)
                q_row["quarantine_reason"] = "duplicate_annotation_conflict"
                quarantine_rows.append(q_row)
                quarantined_paths.add(str(r["image_path"]))

    # Write CSV artifacts
    def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(artifacts_dir / "dms_integrity_audit.csv", audit_rows)
    write_csv(artifacts_dir / "dms_duplicate_groups.csv", dup_rows)
    write_csv(artifacts_dir / "quarantine_manifest.csv", quarantine_rows)
    write_csv(artifacts_dir / "dms_bbox_features.csv", bbox_rows)

    # Materialize clean dataset excluding errors and quarantined conflicts
    copied = 0
    seen_clean_hashes: set[str] = set()
    for r in audit_rows:
        if r["image_error"] or r["label_error"]:
            continue
        if str(r["image_path"]) in quarantined_paths:
            continue
        if str(r["sha256"]) in seen_clean_hashes:
            continue
        seen_clean_hashes.add(str(r["sha256"]))

        split = str(r["split"])
        dst_img = out_dir / split / "images" / str(r["image_name"])
        dst_lbl = out_dir / split / "labels" / Path(str(r["label_path"])).name
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(r["image_path"]), dst_img)
        shutil.copy2(str(r["label_path"]), dst_lbl)
        copied += 1

    data_cfg = {
        "path": str(out_dir.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    with (out_dir / "data.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(data_cfg, f, sort_keys=False)

    print(f"[Stage 1] Audited {len(audit_rows)} images | Duplicate groups: {len(dup_rows)} | Quarantined: {len(quarantine_rows)}")
    print(f"[Stage 1] Clean dataset written to {out_dir} ({copied} unique images).")


def main() -> None:
    parser = argparse.ArgumentParser(description="DMS Stage 1: Dataset Inspection & Cleaning")
    parser.add_argument("--raw-dir", type=Path, required=True, help="Raw YOLO dataset directory containing train/valid/test")
    parser.add_argument("--out-dir", type=Path, default=Path("dms_clean"), help="Output cleaned dataset directory")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("outputs/audit"), help="Directory for audit CSVs")
    args = parser.parse_args()
    inspect_and_clean(args.raw_dir, args.out_dir, args.artifacts_dir)


if __name__ == "__main__":
    main()
