"""Evaluation metrics: IoU, AP@0.5, mAP@0.5, gap count accuracy, and restock accuracy."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

from .detector import CLASSES
from .restock import restock


def box_iou(box_a: list[float], box_b: list[float]) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _average_precision(recalls: list[float], precisions: list[float]) -> float:
    """Compute VOC-style all-point interpolated Average Precision."""
    mrec = [0.0] + recalls + [1.0]
    mpre = [0.0] + precisions + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    ap = 0.0
    for i in range(1, len(mrec)):
        if mrec[i] != mrec[i - 1]:
            ap += (mrec[i] - mrec[i - 1]) * mpre[i]
    return ap


def compute_map(
    preds_by_image: dict[str, list[dict]],
    gts_by_image: dict[str, list[dict]],
    iou_thresh: float = 0.5,
) -> tuple[float, dict[str, float]]:
    """Compute mAP@iou_thresh across all CLASSES and return (mAP, per_class_AP)."""
    per_class_ap: dict[str, float] = {}
    for cls in CLASSES:
        gt_by_img: dict[str, list[tuple[list[float], bool]]] = {}
        total_gt = 0
        for img_name, gts in gts_by_image.items():
            boxes = [[g["box"], False] for g in gts if g["label"] == cls]
            gt_by_img[img_name] = boxes
            total_gt += len(boxes)

        if total_gt == 0:
            continue

        preds = []
        for img_name, dets in preds_by_image.items():
            for d in dets:
                if d["label"] == cls:
                    preds.append((img_name, float(d.get("score", 1.0)), d["box"]))
        preds.sort(key=lambda x: x[1], reverse=True)

        tp = [0] * len(preds)
        fp = [0] * len(preds)
        for idx, (img_name, _, pbox) in enumerate(preds):
            candidates = gt_by_img.get(img_name, [])
            best_iou = 0.0
            best_j = -1
            for j, (gbox, matched) in enumerate(candidates):
                if matched:
                    continue
                iou = box_iou(pbox, gbox)
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_iou >= iou_thresh and best_j >= 0:
                candidates[best_j][1] = True
                tp[idx] = 1
            else:
                fp[idx] = 1

        recalls: list[float] = []
        precisions: list[float] = []
        cum_tp = 0
        cum_fp = 0
        for t, f in zip(tp, fp):
            cum_tp += t
            cum_fp += f
            recalls.append(cum_tp / total_gt)
            precisions.append(cum_tp / (cum_tp + cum_fp))
        per_class_ap[cls] = round(_average_precision(recalls, precisions), 4)

    mean_ap = sum(per_class_ap.values()) / len(per_class_ap) if per_class_ap else 0.0
    return round(mean_ap, 4), per_class_ap


def evaluate_detector(
    detect_fn: Callable[[Path], list[dict]],
    data_dir: Path,
    image_names: list[str] | None = None,
) -> dict:
    """Run detect_fn on image_names (defaults to val.txt) and return full metrics."""
    labels = json.loads((data_dir / "labels.json").read_text())
    planogram = json.loads((data_dir / "planogram.json").read_text())
    if image_names is None:
        val_txt = data_dir / "val.txt"
        if val_txt.exists():
            image_names = [Path(line.strip()).name for line in val_txt.read_text().splitlines() if line.strip()]
        else:
            image_names = list(labels)[-50:]

    gts = {n: labels[n] for n in image_names}
    sub_plan = {n: planogram[n] for n in image_names}

    preds: dict[str, list[dict]] = {}
    t0 = time.perf_counter()
    for n in image_names:
        preds[n] = detect_fn(data_dir / "images" / n)
    elapsed = time.perf_counter() - t0

    map50, per_class = compute_map(preds, gts, iou_thresh=0.5)

    # Gap count per shelf
    shelf_correct = 0
    shelf_total = 0
    for n in image_names:
        for s in sub_plan[n]["shelves"]:
            pred_g = sum(
                1 for d in preds[n]
                if d["label"] == "gap" and d.get("score", 1.0) >= 0.5
                and s["y1"] <= (d["box"][1] + d["box"][3]) / 2 < s["y2"]
            )
            gt_g = sum(
                1 for g in gts[n]
                if g["label"] == "gap"
                and s["y1"] <= (g["box"][1] + g["box"][3]) / 2 < s["y2"]
            )
            shelf_total += 1
            if pred_g == gt_g:
                shelf_correct += 1

    pred_restock = restock(preds, sub_plan)
    gt_restock = restock(gts, sub_plan)
    restock_exact = sum(1 for line in pred_restock if line in set(gt_restock))

    return {
        "num_images": len(image_names),
        "map50": map50,
        "per_class_ap": per_class,
        "shelf_gap_accuracy": round(shelf_correct / max(1, shelf_total), 4),
        "shelf_correct": shelf_correct,
        "shelf_total": shelf_total,
        "restock_pred_count": len(pred_restock),
        "restock_gt_count": len(gt_restock),
        "restock_exact_lines": restock_exact,
        "total_time_s": round(elapsed, 3),
        "ms_per_photo": round(elapsed * 1000 / max(1, len(image_names)), 2),
    }

