# AZ4C Campus Assignment, Level 3: Empty Shelf Detection

Welcome. This is the Level 3 problem of AZ4C's campus drive (computer vision). It should take **about 10 to 12
hours**, and you have **3 days** to submit it. You only need free tools: Python 3.10 or newer, Git, a GitHub account,
and (if you want to train a model) a free Google Colab GPU.

> **Keep the `shelf` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business

Nimbus Mart is a (fictional) supermarket chain. When a shelf goes empty, customers walk away and the sale is lost.
Today a person walks the aisles twice a day to spot gaps. Nimbus Mart has put a fixed camera in front of each shelf
bay and wants a restock list from the photos, like this:

```
Aisle 4, bay 2, shelf 2: 3 gaps, restock Biscuits
```

## The problem

Each photo shows one bay with 3 or 4 shelves. There are 6 products (all fictional brands): **Biscuits, Cereal,
Juice, Soap, Noodles, Tea**. Each has its own pack size and colours. A **gap** is one empty facing: the space where
one pack should stand. The photos are not perfect: the light changes, one side can be darker, there can be a shadow,
price tags hide the bottom of some packs, and there is blur, noise and JPEG compression.

The **planogram** says which product belongs on which part of each shelf. You use it to turn gaps into the list.

## Research first (15 points)

Before you build, compare **two** ways to detect the packs and the gaps, and write it up in `RESEARCH.md` (one page).
Some options:

- a small pretrained **YOLO** model (for example YOLOv8n or YOLO11n from Ultralytics), fine-tuned on your images in
  free Google Colab;
- a **torchvision** detector (for example Faster R-CNN with a MobileNet backbone), fine-tuned the same way;
- **classical computer vision** with numpy and Pillow: colours, edges, the empty back of the shelf, the pack sizes.

Say what you compared, what you chose and why, how many images you labelled or used, and one number that shows it
works: the **mAP@0.5** on images you kept aside. Explain mAP in your own words (what IoU 0.5 means, and what
precision and recall are).

These photos are synthetic, so they are simpler than real store photos. A careful classical method can do well here.
Whatever you choose, tell us what would change on real photos.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** photos in `data/shelves/` (about 30 seconds, about 30 MB):

| File | What it is |
| --- | --- |
| `images/shelf_0001.jpg` ... | 300 photos, 640x480 |
| `labels/shelf_0001.txt` ... | YOLO labels: `class_id cx cy w h` (0 to 1) |
| `labels.json` | the same boxes in pixels: `{"shelf_0001.jpg": [{"label": "Tea", "box": [x1, y1, x2, y2]}]}` |
| `planogram.json` | for each photo: the location and, per shelf, its rows (`y1`, `y2`) and sections (`x1`, `x2`, product) |
| `restock.txt` | the right restock list for these 300 photos (made from the true boxes) |
| `data.yaml`, `train.txt`, `val.txt` | ready for Ultralytics: first 250 photos to train, last 50 to check |

Every student gets different photos, so please use your invitation email: we make new photos from it to check your
work. Don't commit `data/shelves/` (it is in `.gitignore`). In Colab, clone your repo and run `generate.py` there.

## Part A: detect (required)

Write `detect(image_path)` in `shelf/detector.py`. It returns every pack and every gap in one photo:

```python
[{"label": "Biscuits", "box": [x1, y1, x2, y2], "score": 0.93}, {"label": "gap", "box": [...], "score": 0.81}, ...]
```

The docstring is the exact contract. If you train a model, keep the weights in your repo (under 50 MB) and load them
in `detect()`, so it runs offline on our machine. It must handle 50 photos in under 30 minutes on a CPU.

## Part B: the restock list (required)

Write `restock(detections_by_image, planogram)` in `shelf/restock.py`. It places each gap on its shelf and section
and returns lines like `"Aisle 4, bay 2, shelf 2: 3 gaps, restock Biscuits"`. The docstring gives the exact rules.

Write **your own tests** in `tests/` for the cases you found tricky. We read them.

## Licences (all free for this assignment)

- Ultralytics YOLO: **AGPL-3.0**. Fine for a student assignment; a company would need a commercial licence or would
  have to publish its code.
- torchvision: **BSD-3-Clause**. Free to use, including in products.
- numpy, Pillow, pytest: permissive open-source licences.

Say in `RESEARCH.md` which licence your choice has and what it would mean for Nimbus Mart.

## Deliverables

1. A **public GitHub repository** with your code, your tests, `RESEARCH.md`, and this README with the "Your notes"
   section filled in.
2. A **video of at most 5 minutes** (screen and voice): run your code on a few photos, show the restock list, and
   explain one design choice in your own words. Upload it unlisted to YouTube, Loom or Google Drive.

Use the submit link in your invitation email to send us both links before the deadline.

## How we score

| Part | Points |
| --- | --- |
| Hidden checks on 50 new photos made for you: detect runs (5), mAP@0.5 (20), gap count per shelf (10), restock list from true boxes (5), restock list from your own detections (10). Scored in steps, so partial work earns partial points | 50 |
| `RESEARCH.md` | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README and AI note | 5 |
| Level 3 bonus | +10 |

AI tools (ChatGPT, Copilot and others) are allowed. Be honest about how you used them: it counts. Working code you
understand beats clever code you can't explain. Good luck.

## Your notes

### How to run

1. **Generate your dataset** (use the email your invitation was sent to):
   ```bash
   python data/generate.py --me your.email@example.com
   ```
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Run all tests** (sample tests, edge-case tests, and API/database tests):
   ```bash
   python -m pytest
   ```
4. **Launch the full-stack Web UI, Backend API, and SQLite Database**:
   ```bash
   uvicorn app.main:app --reload
   ```
   Then open <http://127.0.0.1:8000> in your browser to inspect shelf detections with bounding-box overlays, run live mAP@0.5 benchmarks, upload photos, and manage the persistent SQLite restock queue.

### What was hard

- **Shadows, side lighting, and price tags**: Global background subtraction and raw RGB matching failed (`0.0787` mAP@0.5) because side lighting and shadows shifted pixel brightness and price tags overlapped the bottom of packs. Sampling the clear upper strip of each shelf per column (`y1+3..y1+11`) and classifying packs using lighting-invariant chromaticity `(R, G, B) / (R+G+B)` plus pack dimensions solved this cleanly (`0.9970` mAP@0.5).
- **Finding the true top edge (`y_top`) of packs**: Scanning downward from the shelf top occasionally caught the shadow line under the upper board. Scanning upward from the bottom of the pack above the price-tag zone until hitting consecutive background rows fixed pack heights and boosted mAP@0.5 from `0.7011` to `0.9970`.

### What I would improve with more time

- Train a `torchvision` Faster R-CNN MobileNetV3 detector (`BSD-3-Clause`) on augmented real-store photos to handle perspective tilt, overlapping packs, and specular reflections.
- Add multi-user store shift authentication and barcode/SKU lookup to the restock queue.

### How I used AI tools

- Used Antigravity AI coding assistant to analyze the starter pack, debug the `y_top` shadow-edge bug via confusion/IoU diagnostics, structure the SQLite + FastAPI backend and responsive web UI, and write edge-case unit tests. All detection logic, evaluation metrics, and tests were verified locally on the generated dataset.

