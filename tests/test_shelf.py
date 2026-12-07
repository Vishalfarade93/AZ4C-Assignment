"""Additional unit and integration tests for edge cases in Parts A and B."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from shelf import CLASSES, detect, restock
from shelf.metrics import box_iou, compute_map, evaluate_detector

DATA = Path(__file__).resolve().parents[1] / "data" / "shelves"


def test_restock_boundary_conditions_and_ordering():
    """Verify half-open [y1, y2) / [x1, x2) boundaries, score=0.5 cutoff, and shelf/section ordering."""
    plan = {
        "img_b.jpg": {
            "location": "Aisle 2, bay 3",
            "shelves": [
                # Intentionally unsorted shelves/sections to verify ordering
                {
                    "shelf": 2,
                    "y1": 120,
                    "y2": 220,
                    "sections": [
                        {"x1": 300, "x2": 640, "product": "Juice"},
                        {"x1": 0, "x2": 300, "product": "Cereal"},
                    ],
                },
                {
                    "shelf": 1,
                    "y1": 10,
                    "y2": 110,
                    "sections": [{"x1": 0, "x2": 640, "product": "Noodles"}],
                },
            ],
        }
    }
    dets = {
        "img_b.jpg": [
            # Centre y = 110 -> excluded from shelf 1 [10, 110) and shelf 2 [120, 220)
            {"label": "gap", "box": [10, 60, 60, 160], "score": 0.9},
            # Exact score == 0.5 -> included in shelf 1
            {"label": "gap", "box": [20, 40, 80, 100], "score": 0.5},
            # Score 0.49 -> ignored
            {"label": "gap", "box": [100, 40, 160, 100], "score": 0.49},
            # Centre x = 300 -> belongs to [300, 640) Juice, not [0, 300) Cereal
            {"label": "gap", "box": [270, 140, 330, 200], "score": 0.8},
            # Two gaps in Cereal [0, 300)
            {"label": "gap", "box": [10, 140, 66, 200], "score": 0.85},
            {"label": "gap", "box": [80, 140, 136, 200], "score": 0.85},
        ]
    }
    assert restock(dets, plan) == [
        "Aisle 2, bay 3, shelf 1: 1 gap, restock Noodles",
        "Aisle 2, bay 3, shelf 2: 2 gaps, restock Cereal",
        "Aisle 2, bay 3, shelf 2: 1 gap, restock Juice",
    ]


def test_restock_handles_missing_image_in_detections():
    """Images present in planogram but missing from detections_by_image should not crash."""
    plan = {
        "missing.jpg": {
            "location": "Aisle 1, bay 1",
            "shelves": [{"shelf": 1, "y1": 10, "y2": 100, "sections": [{"x1": 0, "x2": 640, "product": "Tea"}]}],
        }
    }
    assert restock({}, plan) == []


def test_box_iou_and_compute_map():
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert box_iou([0, 0, 10, 10], [20, 20, 30, 30]) == pytest.approx(0.0)
    gt = {"a.jpg": [{"label": "Tea", "box": [10, 10, 50, 50]}]}
    pred = {"a.jpg": [{"label": "Tea", "box": [10, 10, 50, 50], "score": 0.9}]}
    m_ap, per_cls = compute_map(pred, gt)
    assert m_ap == pytest.approx(1.0)
    assert per_cls["Tea"] == pytest.approx(1.0)


def test_detect_and_restock_on_validation_split():
    """Verify high mAP@0.5, gap accuracy, and restock accuracy on unseen val.txt photos."""
    if not (DATA / "labels.json").exists():
        pytest.skip("run: python data/generate.py --me <your invitation email>")

    metrics = evaluate_detector(detect, DATA)
    assert metrics["map50"] >= 0.85
    assert metrics["shelf_gap_accuracy"] >= 0.90
    assert metrics["ms_per_photo"] < 500.0
    assert metrics["restock_exact_lines"] >= 0.90 * metrics["restock_gt_count"]

    # Ensure every detection conforms to the contract
    val_names = [Path(line.strip()).name for line in (DATA / "val.txt").read_text().splitlines() if line.strip()][:5]
    for name in val_names:
        dets = detect(DATA / "images" / name)
        for d in dets:
            x1, y1, x2, y2 = d["box"]
            assert d["label"] in CLASSES
            assert 0 <= x1 < x2 <= 640
            assert 0 <= y1 < y2 <= 480
            assert 0.0 <= d["score"] <= 1.0

