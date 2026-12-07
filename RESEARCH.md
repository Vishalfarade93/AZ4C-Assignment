# Research note (one page)

## 1. The question

Which way of finding packs and gaps in Nimbus Mart's shelf photos should we use, and does it work?

## 2. What I compared

| | Option A: Global-RGB & Fixed-Shelf Baseline (numpy/Pillow) | Option B: Adaptive Lighting-Normalized Shelf CV (numpy/Pillow) |
| --- | --- | --- |
| How it works (2 lines) | Assumes 3 fixed shelf rows, subtracts global image median RGB, matches raw RGB to brand colours, and divides wide spaces by a fixed 52 px gap width. | Detects shelf boards via top-board RGB profile, estimates local per-column back-wall colour, classifies packs by lighting-invariant chromaticity + size, and infers gaps from local pack widths and spacing. |
| Where it ran (CPU, Colab GPU) | Local CPU (Python 3.13) | Local CPU (Python 3.13) |
| Images used to train or tune | 250 training images (`train.txt`, used to inspect colour/size stats) | 250 training images (`train.txt`, used to verify prototypes and spacing rules) |
| Images kept aside to check | 50 unseen validation images (`val.txt`) | 50 unseen validation images (`val.txt`) |
| Time to train or tune | ~5 minutes (zero gradient training) | ~15 minutes (prototype & threshold tuning, zero gradient training) |
| mAP@0.5 on the kept-aside images | 0.0787 | **0.9970** |
| Gap count right, per shelf (%) | 25.86% (45 / 174 shelves) | **98.85% (172 / 174 shelves)** |
| Time per photo | 21.03 ms | 27.73 ms (1.39 s for 50 photos) |
| Licence | BSD-3-Clause (numpy) + HPND/MIT-CMU (Pillow) | BSD-3-Clause (numpy) + HPND/MIT-CMU (Pillow) |

*(Note: I also considered fine-tuning Ultralytics YOLOv8n in Colab, which carries an **AGPL-3.0** licence—requiring Nimbus Mart to either purchase a commercial licence or open-source its proprietary store software—whereas `numpy` + `Pillow` and `torchvision` BSD-3-Clause are commercially permissive.)*

## 3. What I chose and why

I chose **Option B (Adaptive Lighting-Normalized Shelf CV)**. It achieves **0.9970 mAP@0.5** and **98.85% per-shelf gap accuracy** on 50 unseen photos while running in **27.7 ms per photo on CPU** with zero external model weights (< 0.1 MB code). Its permissive licences (`numpy`, `Pillow`) mean Nimbus Mart can deploy it commercially in-store without AGPL-3.0 obligations or GPU hardware.

## 4. mAP in my own words

**IoU (Intersection over Union)** measures box overlap: area of intersection divided by area of union; **IoU >= 0.5** counts a predicted box as a true positive if it overlaps a ground-truth box of the same class by at least 50%. **Precision** is the fraction of predicted boxes that are correct, while **Recall** is the fraction of actual objects that were found. **AP** (Average Precision) is the area under the precision–recall curve for one class as the confidence threshold varies, and **mAP@0.5** is the mean of AP across all 7 classes (`Biscuits`, `Cereal`, `Juice`, `Soap`, `Noodles`, `Tea`, `gap`).

## 5. One number that shows it works

**mAP@0.5 of 0.9970** on 50 unseen validation photos (`val.txt`), with **98.85% exact gap count per shelf** (172 / 174 shelves) and **190 / 192 exact restock lines**.

## 6. What would change on real store photos

In these synthetic photos, shelves are perfectly horizontal, packs stand upright in non-overlapping single rows, and the back wall is a uniform colour. On real store photos, camera perspective tilt, overlapping/fallen packs, varied lighting reflections on plastic/foil, and cluttered backgrounds would break pure colour/row heuristics. For real stores, I would keep a `torchvision` (BSD-3-Clause) or YOLO detector trained on labelled real store bays, plus perspective rectification using shelf-edge keypoints.

## 7. Sources

- NumPy documentation: https://numpy.org/doc/stable/
- Pillow (PIL Fork) documentation: https://pillow.readthedocs.io/
- PASCAL VOC mAP evaluation metric overview: https://jonathan-hui.medium.com/map-mean-average-precision-for-object-detection-45c121a31173
