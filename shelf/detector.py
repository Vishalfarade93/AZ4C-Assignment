"""Part A: find the packs and the gaps in one shelf photo.

Classical computer-vision pipeline using only numpy and Pillow:
1. Locate shelf boards by matching against the top-board RGB profile (lighting-aware).
2. Estimate the local back-of-shelf colour profile per column from the clear upper strip of each shelf.
3. Segment foreground packs above the price-tag zone and classify them using
   lighting-invariant chromaticity + pack dimensions.
4. Infer empty facings ("gap") in intervals between packs using local pack widths and shelf spacing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["Biscuits", "Cereal", "Juice", "Soap", "Noodles", "Tea", "gap"]

# Expected (width, height, r_chrom, g_chrom, b_chrom) prototypes for the 6 products.
# Chromaticity (R, G, B) / (R + G + B) is invariant to multiplicative lighting & shadows.
_PROTOTYPES: dict[str, tuple[float, float, float, float, float]] = {
    "Biscuits": (72.0, 46.0, 0.545, 0.315, 0.140),
    "Cereal": (56.0, 84.0, 0.495, 0.370, 0.135),
    "Juice": (34.0, 78.0, 0.250, 0.485, 0.265),
    "Soap": (46.0, 32.0, 0.265, 0.340, 0.395),
    "Noodles": (60.0, 58.0, 0.620, 0.205, 0.175),
    "Tea": (46.0, 66.0, 0.375, 0.220, 0.405),
}

_PACK_SIZES: dict[str, tuple[int, int]] = {
    "Biscuits": (72, 46),
    "Cereal": (56, 84),
    "Juice": (34, 78),
    "Soap": (46, 32),
    "Noodles": (60, 58),
    "Tea": (46, 66),
}


def _find_shelves(arr: np.ndarray) -> list[tuple[int, int]]:
    """Return [(y1, y2), ...] for each shelf row in the image."""
    h, w, _ = arr.shape
    # Top board (y=2..6) has no packs or price tags and captures horizontal lighting/shadows.
    board_profile = np.median(arr[2:7, :, :], axis=0)  # (W, 3)
    diff = np.linalg.norm(arr - board_profile[None, :, :], axis=2)
    is_board_row = (diff < 24.0).mean(axis=1) > 0.72

    # Group contiguous board rows into bands.
    boards: list[tuple[int, int]] = []
    in_band = False
    start = 0
    for y in range(h):
        if is_board_row[y] and not in_band:
            start = y
            in_band = True
        elif not is_board_row[y] and in_band:
            if y - start >= 6:
                boards.append((start, y))
            in_band = False
    if in_band and h - start >= 6:
        boards.append((start, h))

    shelves: list[tuple[int, int]] = []
    for i in range(len(boards) - 1):
        y1 = boards[i][1]
        y2 = boards[i + 1][0]
        if y2 - y1 >= 40:
            shelves.append((y1, y2))

    # Fallback if board detection missed the bottom or top board
    if not shelves:
        n = 3
        top, bottom, mid = 10, 20, 12
        level = (h - top - bottom - (n - 1) * mid) // n
        shelves = [(top + s * (level + mid), top + s * (level + mid) + level) for s in range(n)]
    return shelves


def _classify_pack(patch: np.ndarray, w_box: float, h_box: float) -> tuple[str, float]:
    """Classify a pack patch into one of the 6 product classes with confidence."""
    # Sample central region to avoid border/price-tag artefacts
    ph, pw, _ = patch.shape
    y_a, y_b = max(0, int(ph * 0.12)), max(1, int(ph * 0.82))
    x_a, x_b = max(0, int(pw * 0.12)), max(1, int(pw * 0.88))
    roi = patch[y_a:y_b, x_a:x_b]
    # Use median RGB to be robust to text/stripes/ellipses on the pack
    med_rgb = np.median(roi.reshape(-1, 3), axis=0)
    total = float(med_rgb.sum()) + 1e-5
    r_c, g_c, b_c = med_rgb[0] / total, med_rgb[1] / total, med_rgb[2] / total

    best_cls = "Biscuits"
    best_dist = float("inf")
    dists: list[float] = []
    for cls, (pw_ref, ph_ref, pr, pg, pb) in _PROTOTYPES.items():
        d_size = ((w_box - pw_ref) / 10.0) ** 2 + ((h_box - ph_ref) / 12.0) ** 2
        d_col = ((r_c - pr) / 0.08) ** 2 + ((g_c - pg) / 0.08) ** 2 + ((b_c - pb) / 0.08) ** 2
        dist = 0.45 * d_size + 0.55 * d_col
        dists.append(dist)
        if dist < best_dist:
            best_dist = dist
            best_cls = cls

    # Convert distance to a calibrated confidence in [0.5, 0.99]
    dists.sort()
    margin = (dists[1] - dists[0]) if len(dists) > 1 else 1.0
    score = min(0.99, max(0.55, 0.96 - 0.04 * best_dist + 0.02 * min(margin, 3.0)))
    return best_cls, round(float(score), 4)


def _detect_packs_on_shelf(
    arr: np.ndarray, y1: int, y2: int
) -> list[dict]:
    """Detect all visible product packs on a single shelf [y1, y2]."""
    _, w_img, _ = arr.shape
    # Upper strip (y1+3 .. y1+11) is clear of packs and gives local back-wall RGB per column
    strip_top = min(y2 - 1, y1 + 3)
    strip_bot = min(y2, y1 + 11)
    if strip_bot <= strip_top:
        return []
    back_profile = np.median(arr[strip_top:strip_bot, :, :], axis=0)  # (W, 3)

    # Search body above price-tag zone (y2 - 8)
    body_top = min(y2 - 1, y1 + 8)
    body_bot = max(body_top + 1, y2 - 8)
    body = arr[body_top:body_bot, :, :]
    diff = np.linalg.norm(body - back_profile[None, :, :], axis=2)

    # Adaptive threshold based on background noise in the upper strip
    strip_noise = np.std(arr[strip_top:strip_bot, :, :], axis=0).mean()
    fg_thresh = max(24.0, min(42.0, 20.0 + 1.8 * float(strip_noise)))
    col_fg_count = (diff > fg_thresh).sum(axis=0)
    is_fg_col = col_fg_count >= 14

    # Find contiguous horizontal foreground segments
    packs: list[dict] = []
    in_seg = False
    seg_start = 0
    for x in range(w_img):
        if is_fg_col[x] and not in_seg:
            seg_start = x
            in_seg = True
        elif not is_fg_col[x] and in_seg:
            if x - seg_start >= 22:
                packs.append(_finalize_pack(arr, back_profile, fg_thresh, seg_start, x, y1, y2))
            in_seg = False
    if in_seg and w_img - seg_start >= 22:
        packs.append(_finalize_pack(arr, back_profile, fg_thresh, seg_start, w_img, y1, y2))

    return [p for p in packs if p is not None]


def _finalize_pack(
    arr: np.ndarray,
    back_profile: np.ndarray,
    fg_thresh: float,
    x1: int,
    x2: int,
    y1: int,
    y2: int,
) -> dict | None:
    """Refine top edge of a pack segment and classify it."""
    seg = arr[y1 + 2 : y2 - 6, x1:x2, :]
    if seg.shape[0] < 16 or seg.shape[1] < 20:
        return None
    diff = np.linalg.norm(seg - back_profile[None, x1:x2, :], axis=2)
    row_fg = (diff > fg_thresh).mean(axis=1) > 0.45

    # Scan upward from the bottom of the segment (above price tags) to find the pack's true top edge,
    # avoiding any shadow or noise near y1+2.
    start_row = len(row_fg) - 1
    while start_row >= 0 and not row_fg[start_row]:
        start_row -= 1
    if start_row < 10:
        return None

    top_row = start_row
    non_fg_streak = 0
    for r in range(start_row, -1, -1):
        if row_fg[r]:
            top_row = r
            non_fg_streak = 0
        else:
            non_fg_streak += 1
            if non_fg_streak >= 2:
                break

    y_top = y1 + 2 + int(top_row)
    y_bot = y2
    if y_bot - y_top < 20:
        return None

    cls, score = _classify_pack(arr[y_top:y_bot, x1:x2, :], x2 - x1, y_bot - y_top)
    return {
        "label": cls,
        "box": [int(x1), int(y_top), int(x2), int(y_bot)],
        "score": score,
    }


def _estimate_spacing(packs: list[dict], w_img: int) -> float:
    """Estimate normal inter-pack spacing on a shelf from observed small gaps."""
    if not packs:
        return 12.0
    intervals: list[int] = [packs[0]["box"][0], w_img - packs[-1]["box"][2]]
    for i in range(len(packs) - 1):
        intervals.append(packs[i + 1]["box"][0] - packs[i]["box"][2])
    small = [g for g in intervals if 3 <= g <= 34]
    if small:
        return float(np.median(small))
    return 12.0


def _infer_gaps_on_shelf(
    packs: list[dict], y1: int, y2: int, w_img: int
) -> list[dict]:
    """Infer empty-facing gap boxes in intervals between/around detected packs."""
    gaps: list[dict] = []
    spacing = _estimate_spacing(packs, w_img)
    level = y2 - y1

    # Build list of (interval_x1, interval_x2, left_pack, right_pack)
    intervals: list[tuple[int, int, dict | None, dict | None]] = []
    if not packs:
        intervals.append((0, w_img, None, None))
    else:
        intervals.append((0, packs[0]["box"][0], None, packs[0]))
        for i in range(len(packs) - 1):
            intervals.append((packs[i]["box"][2], packs[i + 1]["box"][0], packs[i], packs[i + 1]))
        intervals.append((packs[-1]["box"][2], w_img, packs[-1], None))

    for ex1, ex2, left_p, right_p in intervals:
        span = ex2 - ex1
        # Choose candidate product size from neighbouring packs
        if left_p and right_p and left_p["label"] == right_p["label"]:
            nw, nh = _PACK_SIZES[left_p["label"]]
        elif left_p and right_p:
            # Pick whichever neighbour's width fits the span more cleanly
            lw, lh = _PACK_SIZES[left_p["label"]]
            rw, rh = _PACK_SIZES[right_p["label"]]
            lk = max(1, round((span - spacing) / (lw + spacing)))
            rk = max(1, round((span - spacing) / (rw + spacing)))
            l_err = abs(span - (lk * lw + (lk + 1) * spacing))
            r_err = abs(span - (rk * rw + (rk + 1) * spacing))
            nw, nh = (lw, lh) if l_err <= r_err else (rw, rh)
        elif left_p:
            nw, nh = _PACK_SIZES[left_p["label"]]
        elif right_p:
            nw, nh = _PACK_SIZES[right_p["label"]]
        else:
            nw, nh = (52, min(60, max(30, level - 16)))

        if span < nw + 0.6 * spacing:
            continue

        k = max(1, round((span - spacing) / (nw + spacing)))
        # Confidence based on how cleanly k facings fit the empty span
        expected = k * nw + (k + 1) * spacing
        fit_err = abs(span - expected) / max(nw, 1)
        score = round(float(min(0.95, max(0.55, 0.92 - 0.18 * fit_err))), 4)

        step = (span - k * nw) / (k + 1)
        for j in range(k):
            gx1 = int(round(ex1 + step * (j + 1) + j * nw))
            gx2 = gx1 + nw
            gy1 = max(y1 + 2, y2 - nh)
            gaps.append({
                "label": "gap",
                "box": [gx1, gy1, gx2, y2],
                "score": score,
            })

    return gaps


def detect(image_path: str | Path) -> list[dict]:
    """Every pack and every gap in one shelf photo (a 640x480 JPEG like those in data/shelves/images).

    Return one dict per object:
        {"label": str, "box": [x1, y1, x2, y2], "score": float}
    - label: one of CLASSES. "gap" means one empty facing: the space where one pack should stand.
      Two empty facings side by side are two gaps, each with its own box.
    - box: in pixels, x1 < x2 and y1 < y2, with (0, 0) the top-left corner of the photo.
    - score: your confidence from 0 to 1. Boxes with score >= 0.5 are the ones you "found": only they count for
      the gap counts and the restock list. Lower scores still count for mAP, so you may return them too.
    """
    with Image.open(image_path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32)

    _, w_img, _ = arr.shape
    shelves = _find_shelves(arr)
    results: list[dict] = []
    for y1, y2 in shelves:
        packs = _detect_packs_on_shelf(arr, y1, y2)
        gaps = _infer_gaps_on_shelf(packs, y1, y2, w_img)
        results.extend(packs)
        results.extend(gaps)
    return results
