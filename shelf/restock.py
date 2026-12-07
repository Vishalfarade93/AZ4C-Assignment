"""Part B: turn the detections into a restock list the store team can act on."""
from __future__ import annotations


def _box_center(box: list[float]) -> tuple[float, float]:
    """Return the (cx, cy) centre coordinates of a [x1, y1, x2, y2] box."""
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def _find_shelf_and_section(
    cx: float, cy: float, shelves: list[dict]
) -> tuple[int, int, str] | None:
    """Locate the (shelf_number, section_index, product) containing (cx, cy)."""
    for shelf in sorted(shelves, key=lambda s: s["shelf"]):
        if shelf["y1"] <= cy < shelf["y2"]:
            for idx, section in enumerate(shelf["sections"]):
                if section["x1"] <= cx < section["x2"]:
                    return shelf["shelf"], idx, section["product"]
            return None
    return None


def restock(
    detections_by_image: dict[str, list[dict]], planogram: dict[str, dict]
) -> list[str]:
    """The restock list for a set of shelf photos.

    detections_by_image: {"shelf_0001.jpg": [what detect() returned for that photo], ...}
    planogram: as in data/shelves/planogram.json:
        {"shelf_0001.jpg": {"location": "Aisle 1, bay 1", "shelves": [
            {"shelf": 1, "y1": 11, "y2": 113, "sections": [{"x1": 0, "x2": 210, "product": "Cereal"}, ...]},
            ...]}}

    Count the gaps: detections with label "gap" and score >= 0.5. A gap belongs to the shelf where
    y1 <= the centre y of its box < y2, and to the section where x1 <= the centre x of its box < x2.
    For every section with at least one gap, write one line:
        "Aisle 1, bay 1, shelf 2: 3 gaps, restock Biscuits"     ("1 gap" when there is only one)
    Lines go photo by photo in planogram order, then shelf 1 (the top) first, then sections left to right.
    """
    lines: list[str] = []

    for image_name, bay in planogram.items():
        location = bay["location"]
        shelves = sorted(bay["shelves"], key=lambda s: s["shelf"])
        detections = detections_by_image.get(image_name, [])

        counts: dict[tuple[int, int], int] = {}
        for det in detections:
            if det.get("label") != "gap" or det.get("score", 1.0) < 0.5:
                continue
            cx, cy = _box_center(det["box"])
            match = _find_shelf_and_section(cx, cy, shelves)
            if match is not None:
                shelf_num, sec_idx, _ = match
                key = (shelf_num, sec_idx)
                counts[key] = counts.get(key, 0) + 1

        for shelf in shelves:
            shelf_num = shelf["shelf"]
            sections = sorted(shelf["sections"], key=lambda sec: sec["x1"])
            for sec_idx, section in enumerate(sections):
                # Find original index if sections weren't pre-sorted
                orig_idx = shelf["sections"].index(section)
                count = counts.get((shelf_num, orig_idx), 0)
                if count > 0:
                    unit = "gap" if count == 1 else "gaps"
                    lines.append(
                        f"{location}, shelf {shelf_num}: {count} {unit}, restock {section['product']}"
                    )

    return lines
