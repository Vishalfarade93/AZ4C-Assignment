"""FastAPI backend for Nimbus Mart Empty Shelf Detection & Restock System (in-memory)."""
from __future__ import annotations

import json
import re
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from shelf import detect, restock
from shelf.metrics import evaluate_detector

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "shelves"
UPLOAD_DIR = ROOT / "data" / "uploads"
STATIC_DIR = Path(__file__).resolve().parent / "static"

_RESTOCK_RE = re.compile(
    r"^(?P<location>.+), shelf (?P<shelf>\d+): (?P<count>\d+) gaps?, restock (?P<product>.+)$"
)

# In-memory store (zero database setup required)
_STATE: dict = {
    "runs": [],
    "tasks": [],
    "next_run_id": 1,
    "next_task_id": 1,
}


@asynccontextmanager
async def lifespan(_: FastAPI):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(
    title="Nimbus Mart · Shelf Vision & Restock",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ScanRequest(BaseModel):
    split: str = "val"  # "sample" (12), "val" (50), or "all" (300)
    notes: str = ""


class RestockStatusUpdate(BaseModel):
    status: str


def _load_planogram() -> dict[str, dict]:
    plan_path = DATA_DIR / "planogram.json"
    if not plan_path.exists():
        return {}
    return json.loads(plan_path.read_text())


def _parse_restock_items(
    detections_by_image: dict[str, list[dict]], planogram: dict[str, dict]
) -> list[dict]:
    items: list[dict] = []
    for img_name, bay in planogram.items():
        if img_name not in detections_by_image:
            continue
        lines = restock({img_name: detections_by_image[img_name]}, {img_name: bay})
        for line in lines:
            m = _RESTOCK_RE.match(line)
            if not m:
                continue
            items.append(
                {
                    "image_name": img_name,
                    "location": m.group("location"),
                    "shelf_num": int(m.group("shelf")),
                    "gap_count": int(m.group("count")),
                    "product": m.group("product"),
                    "line_text": line,
                }
            )
    return items


def _record_run(
    source: str,
    detections_by_image: dict[str, list[dict]],
    restock_items: list[dict],
    avg_ms_per_photo: float,
    notes: str,
) -> int:
    run_id = _STATE["next_run_id"]
    _STATE["next_run_id"] += 1
    now = datetime.now(timezone.utc).isoformat()
    total_packs = sum(
        1 for dets in detections_by_image.values() for d in dets if d["label"] != "gap"
    )
    total_gaps = sum(
        1
        for dets in detections_by_image.values()
        for d in dets
        if d["label"] == "gap" and d.get("score", 1.0) >= 0.5
    )
    _STATE["runs"].insert(
        0,
        {
            "id": run_id,
            "created_at": now,
            "source": source,
            "image_count": len(detections_by_image),
            "total_packs": total_packs,
            "total_gaps": total_gaps,
            "avg_ms_per_photo": round(avg_ms_per_photo, 2),
            "notes": notes,
        },
    )
    for item in restock_items:
        task_id = _STATE["next_task_id"]
        _STATE["next_task_id"] += 1
        _STATE["tasks"].append(
            {
                "id": task_id,
                "run_id": run_id,
                "status": "pending",
                "updated_at": now,
                **item,
            }
        )
    return run_id


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    planogram = _load_planogram()
    return {
        "status": "ok",
        "dataset_ready": bool(planogram),
        "image_count": len(planogram),
    }


@app.get("/api/dashboard")
def dashboard():
    tasks = _STATE["tasks"]
    pending = [t for t in tasks if t["status"] == "pending"]
    restocked = [t for t in tasks if t["status"] == "restocked"]
    by_prod: dict[str, int] = {}
    for t in pending:
        by_prod[t["product"]] = by_prod.get(t["product"], 0) + t["gap_count"]
    gaps_by_product = [
        {"product": k, "gaps": v}
        for k, v in sorted(by_prod.items(), key=lambda kv: kv[1], reverse=True)
    ]
    return {
        "stats": {
            "total_runs": len(_STATE["runs"]),
            "pending_tasks": len(pending),
            "restocked_tasks": len(restocked),
            "latest_run": _STATE["runs"][0] if _STATE["runs"] else None,
            "gaps_by_product": gaps_by_product,
        },
        "runs": _STATE["runs"][:10],
    }


@app.get("/api/shelves")
def list_shelves(q: str = "", limit: int = Query(60, ge=1, le=300), offset: int = Query(0, ge=0)):
    planogram = _load_planogram()
    q_low = q.strip().lower()
    items = []
    for name, bay in planogram.items():
        if q_low and q_low not in name.lower() and q_low not in bay["location"].lower():
            continue
        products = sorted({sec["product"] for sh in bay["shelves"] for sec in sh["sections"]})
        items.append(
            {
                "image_name": name,
                "location": bay["location"],
                "shelf_count": len(bay["shelves"]),
                "products": products,
                "image_url": f"/api/images/{name}",
            }
        )
    return {"total": len(items), "items": items[offset : offset + limit]}


@app.get("/api/images/{image_name}")
def get_image(image_name: str):
    safe_name = Path(image_name).name
    for folder in (DATA_DIR / "images", UPLOAD_DIR):
        candidate = folder / safe_name
        if candidate.exists() and candidate.is_file():
            return FileResponse(candidate)
    raise HTTPException(status_code=404, detail="Image not found")


@app.get("/api/shelves/{image_name}")
def inspect_shelf(image_name: str):
    safe_name = Path(image_name).name
    img_path = DATA_DIR / "images" / safe_name
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Shelf image not found")

    planogram = _load_planogram()
    bay = planogram.get(safe_name)
    t0 = time.perf_counter()
    dets = detect(img_path)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    restock_lines = restock({safe_name: dets}, {safe_name: bay}) if bay else []

    return {
        "image_name": safe_name,
        "image_url": f"/api/images/{safe_name}",
        "location": bay["location"] if bay else "Unknown",
        "planogram": bay,
        "detections": dets,
        "restock_lines": restock_lines,
        "inference_ms": elapsed_ms,
    }


@app.post("/api/scans/run")
def run_scan(req: ScanRequest):
    planogram = _load_planogram()
    if not planogram:
        raise HTTPException(
            status_code=400,
            detail="Dataset not generated yet. Run: python data/generate.py --me <your-email>",
        )

    all_names = list(planogram.keys())
    if req.split == "sample":
        names = all_names[:12]
    elif req.split == "val":
        val_file = DATA_DIR / "val.txt"
        if val_file.exists():
            names = [Path(l.strip()).name for l in val_file.read_text().splitlines() if l.strip()]
        else:
            names = all_names[-50:]
    elif req.split == "all":
        names = all_names
    else:
        raise HTTPException(status_code=400, detail="split must be 'sample', 'val', or 'all'")

    dets_by_img: dict[str, list[dict]] = {}
    t0 = time.perf_counter()
    for name in names:
        dets_by_img[name] = detect(DATA_DIR / "images" / name)
    elapsed_ms = (time.perf_counter() - t0) * 1000 / max(1, len(names))

    sub_plan = {n: planogram[n] for n in names}
    restock_items = _parse_restock_items(dets_by_img, sub_plan)
    run_id = _record_run(
        source=f"dataset:{req.split}",
        detections_by_image=dets_by_img,
        restock_items=restock_items,
        avg_ms_per_photo=elapsed_ms,
        notes=req.notes or f"Batch scan on {len(names)} {req.split} images",
    )
    return {
        "run_id": run_id,
        "image_count": len(names),
        "restock_count": len(restock_items),
        "avg_ms_per_photo": round(elapsed_ms, 2),
    }


@app.post("/api/scans/upload")
async def upload_and_scan(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    safe_name = f"upload_{int(time.time())}_{Path(file.filename).name}"
    dest = UPLOAD_DIR / safe_name
    dest.write_bytes(await file.read())

    t0 = time.perf_counter()
    try:
        dets = detect(dest)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    gaps = [d for d in dets if d["label"] == "gap" and d.get("score", 1.0) >= 0.5]
    restock_items = (
        [
            {
                "image_name": safe_name,
                "location": "Uploaded Bay",
                "shelf_num": 1,
                "gap_count": len(gaps),
                "product": "Mixed / Check Bay",
                "line_text": f"Uploaded Bay: {len(gaps)} gap{'s' if len(gaps) != 1 else ''} detected",
            }
        ]
        if gaps
        else []
    )
    run_id = _record_run(
        source="upload",
        detections_by_image={safe_name: dets},
        restock_items=restock_items,
        avg_ms_per_photo=elapsed_ms,
        notes=f"Uploaded photo: {file.filename}",
    )
    return {
        "run_id": run_id,
        "image_name": safe_name,
        "image_url": f"/api/images/{safe_name}",
        "detections": dets,
        "gap_count": len(gaps),
        "inference_ms": elapsed_ms,
    }


@app.get("/api/restock")
def get_restock(status: str | None = None, format: str = "json"):
    tasks = _STATE["tasks"]
    if status in ("pending", "restocked"):
        tasks = [t for t in tasks if t["status"] == status]
    if format == "txt":
        return PlainTextResponse("\n".join(t["line_text"] for t in tasks))
    return {"total": len(tasks), "items": tasks}


@app.patch("/api/restock/{task_id}")
def patch_restock(task_id: int, body: RestockStatusUpdate):
    if body.status not in ("pending", "restocked"):
        raise HTTPException(status_code=400, detail="status must be 'pending' or 'restocked'")
    for task in _STATE["tasks"]:
        if task["id"] == task_id:
            task["status"] = body.status
            task["updated_at"] = datetime.now(timezone.utc).isoformat()
            return task
    raise HTTPException(status_code=404, detail="Restock task not found")


@app.get("/api/evaluate")
def evaluate():
    if not (DATA_DIR / "labels.json").exists():
        raise HTTPException(
            status_code=400,
            detail="Dataset not generated yet. Run: python data/generate.py --me <your-email>",
        )
    return evaluate_detector(detect, DATA_DIR)
