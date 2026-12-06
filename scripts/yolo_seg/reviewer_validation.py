"""Two date-grouped folds for the untrained fourth row of the same tray."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon
from ultralytics import YOLO

from prepare_dataset import ROOT, build_patches
from annotations import PLANT_LABELS, ROW4_LABELS, SEEDLING_IMAGES, SAMPLE, load_annotation


# Hand-traced pot-strip boundaries in a 600 x 400 preview of each oriented frame.
# Corners are ordered top-left, top-right, bottom-right, bottom-left.
REGIONS = {
    "722": (((262, 278), (479, 275), (478, 333), (263, 333)), ((479, 275), (534, 274), (531, 333), (478, 333))),
    "724": (((317, 222), (530, 222), (531, 277), (317, 279)), ((530, 222), (584, 220), (585, 276), (531, 277))),
    "726": (((279, 227), (485, 226), (487, 280), (280, 283)), ((485, 226), (536, 228), (536, 280), (487, 280))),
    "728": (((305, 216), (515, 214), (514, 270), (306, 273)), ((515, 214), (568, 216), (566, 270), (514, 270))),
    "730": (((272, 225), (488, 219), (490, 272), (273, 276)), ((488, 219), (543, 222), (543, 271), (490, 272))),
    "801": (((319, 213), (523, 215), (523, 269), (320, 272)), ((523, 215), (574, 218), (572, 270), (523, 269))),
    "803": (((286, 228), (490, 224), (491, 280), (286, 285)), ((490, 224), (539, 225), (536, 278), (491, 280))),
    "805": (((275, 227), (489, 224), (489, 279), (276, 277)), ((489, 224), (540, 229), (538, 280), (489, 279))),
}
EPOCHS = 100
CONFIDENCE = 0.25
MATCH_IOU = 0.50
NMS_IOU = 0.40
NMS_CONTAINMENT = 0.60
WEIGHTS = ROOT / "yolo11n-seg.pt"
MANIFEST_HEADER = ["name", "split", "image", "label", "x0", "y0", "x1", "y1"]
FOLDS = (
    ("A", "801", SEEDLING_IMAGES[::2]),
    ("B", "726", SEEDLING_IMAGES[1::2]),
)


def frame(stem):
    image, points, _, _, scale = load_annotation(stem, include_row4=True)
    if stem == "730":
        image = image.transpose(Image.Transpose.ROTATE_270)
        points = {k: np.column_stack((image.width - 1 - v[:, 1], v[:, 0])) for k, v in points.items()}
    regions = [Polygon(np.array(r) * [image.width / 600, image.height / 400]) for r in REGIONS[stem]]
    cutoff = math.floor((min(y for r in REGIONS[stem] for _, y in r) - 8) * image.height / 400)
    # Validate the pre-drawn exclusion against the entire annotated fourth row.
    assert min(points[k][:, 1].min() for k in ROW4_LABELS) > cutoff, stem
    return image, points, scale, regions, cutoff


def geometries(points):
    return {k: g if g.is_valid else g.buffer(0) for k, v in points.items() if (g := Polygon(v)).area > 0}


def training_source(stem):
    image, points, _, _, cutoff = frame(stem)
    source = image.crop((0, 0, image.width, cutoff))
    polygons = {k: points[k] for k in sorted(PLANT_LABELS)}
    if any(Polygon(v).centroid.y >= cutoff for v in polygons.values()):
        raise ValueError(f"{stem}: exclusion line removes an upper-row crown")
    return source, polygons


def save_csv(path, rows, fields=None):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_fold(fold, test, validation, frame_cutoff):
    dataset = fold / "dataset"
    dataset.mkdir(exist_ok=True)
    records = []
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (dataset / kind / split).mkdir(parents=True, exist_ok=True)
    for stem in SEEDLING_IMAGES:
        if stem in test:
            continue
        split = "val" if stem == validation else "train"
        lines, counts = build_patches(stem, split, dataset, source=training_source(stem))
        assert counts[split] == 27
        records.extend(dict(zip(MANIFEST_HEADER, row)) for row in csv.reader(lines))
    (dataset / "dataset.yaml").write_text(
        "train: images/train\nval: images/val\nnames:\n  0: seedling\n", encoding="utf-8"
    )
    save_csv(fold / "training_manifest.csv", records)
    assert all(r["image"] not in test and int(r["y1"]) <= frame_cutoff[r["image"]] for r in records)
    return dataset / "dataset.yaml"


def predict_strip(model, image, regions, device):
    combined = regions[0].union(regions[1])
    x, y, X, Y = combined.bounds
    size = round(1.7 * (X - x) / 5)
    stride = size // 2

    def starts(lo, hi, limit):
        first = max(0, round(lo - size / 3))
        last = min(limit - size, max(first, round(hi + size / 3 - size)))
        return sorted(set([*range(first, last + 1, stride), last]))

    # Interleave overlapping windows. Windows cover the pot strip and surrounding context.
    windows = [(x0, y0, x0 + size, y0 + size)
               for x0 in starts(x, X, image.width) for y0 in starts(y, Y, image.height)]
    # Place at least one window well around the row vertically.
    middle = max(0, min(image.height - size, round((y + Y - size) / 2)))
    windows = sorted(set(windows + [(x0, middle, x0 + size, middle + size)
                                    for x0 in starts(x, X, image.width)]))
    crops = [image.crop(w) for w in windows]
    results = model.predict(crops, imgsz=416, conf=CONFIDENCE, device=device, verbose=False)
    candidates = []
    for (x0, y0, X0, Y0), result in zip(windows, results):
        if result.masks is None:
            continue
        for xy, confidence in zip(result.masks.xy, result.boxes.conf.cpu().numpy()):
            if len(xy) < 3:
                continue
            p = Polygon(xy + [x0, y0])
            if not p.is_valid:
                p = p.buffer(0)
            if p.is_empty or p.area <= 10:
                continue
            px, py, pX, pY = p.bounds
            if min(px-x0, py-y0, X0-pX, Y0-pY) <= 4:
                continue
            if combined.covers(p.centroid):
                candidates.append((p, float(confidence)))
    keep = []
    for p, confidence in sorted(candidates, key=lambda item: -item[1]):
        duplicate = False
        for q, _ in keep:
            overlap = p.intersection(q).area
            if overlap / (p.area + q.area - overlap) > NMS_IOU or overlap / min(p.area, q.area) > NMS_CONTAINMENT:
                duplicate = True
                break
        if not duplicate:
            keep.append((p, confidence))
    return keep, windows


def match_targets(targets, detections):
    ious = np.zeros((len(targets), len(detections)))
    for i, (_, target) in enumerate(targets):
        for j, (pred, _) in enumerate(detections):
            intersection = target.intersection(pred).area
            ious[i, j] = intersection / (target.area + pred.area - intersection)
    scores = np.where(ious >= MATCH_IOU, ious + len(targets) + 1, 0)
    ii, jj = linear_sum_assignment(scores, maximize=True)
    return {i: (j, float(ious[i, j])) for i, j in zip(ii, jj) if scores[i, j] > 0}


def score_frame(stem, destination, model, device):
    from shapely.geometry import mapping

    image, points, scale, regions, cutoff = frame(stem)
    polys = geometries(points)
    predictions, windows = predict_strip(model, image, regions, device)
    rows, features = [], []
    for group, region, names in zip(("primary", "partial"), regions,
                                    (("c4r5", "c4r6", "c4r7", "c4r8"), ("c4r9",))):
        targets = [(name, polys[name]) for name in names]
        assert all(region.covers(p.centroid) for _, p in targets), stem
        preds = [(p, conf) for p, conf in predictions
                 if (regions[0].covers(p.centroid)) == (group == "primary")]
        matches = match_targets(targets, preds)
        used = {j for j, _ in matches.values()}
        for i, (name, p) in enumerate(targets):
            features.append(dict(role="reference", status="matched" if i in matches else "missed",
                                 group=group, label=name, geometry=mapping(p)))
            j, iou = matches.get(i, (None, None))
            rows.append(dict(date=stem, group=group, plant=name, status="matched" if j is not None else "missed",
                             iou=iou, confidence=preds[j][1] if j is not None else None,
                             reference_mm2=p.area * scale**2,
                             predicted_mm2=preds[j][0].area * scale**2 if j is not None else None))
        for j, (p, conf) in enumerate(preds):
            status = "matched" if j in used else ("extra" if group == "primary" else "unscored")
            features.append(dict(role="prediction", status=status, group=group, label=f"{group}-{j+1}",
                                 confidence=conf, geometry=mapping(p)))
            if j not in used:
                rows.append(dict(date=stem, group=group, plant="", status=status,
                                 iou=None, confidence=conf, reference_mm2=None, predicted_mm2=p.area * scale**2))
    save_csv(destination / "detections.csv", rows)
    (destination / "geometry.json").write_text(json.dumps(dict(date=stem, regions=[mapping(r) for r in regions],
        windows=windows, training_cutoff=cutoff, mm_per_px=scale, objects=features)), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT.parent.parent / "results/reviewer_validation")
    parser.add_argument("--device", default="0")
    parser.add_argument("--rescore", action="store_true",
                        help="Run inference again from the supplied final checkpoints.")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    frame_cutoff = {stem: frame(stem)[-1] for stem in SEEDLING_IMAGES}
    config = dict(folds=FOLDS, epochs=EPOCHS, seed=0, confidence=CONFIDENCE, match_iou=MATCH_IOU,
                  nms_iou=NMS_IOU, nms_containment=NMS_CONTAINMENT, regions=REGIONS,
                  cutoffs=frame_cutoff, pretrained_sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
                  input_sha256={stem: {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                                       for f in SAMPLE.glob(f"{stem}.*")} for stem in SEEDLING_IMAGES})
    protocol = output / "protocol.json"
    serialized = json.dumps(config, indent=2)
    if protocol.exists() and protocol.read_text(encoding="utf-8") != serialized:
        raise RuntimeError("Use another output directory for a changed protocol or input.")
    protocol.write_text(serialized, encoding="utf-8")
    for name, validation, test in FOLDS:
        fold = output / f"fold_{name}"
        if not args.rescore and all((output / f"holdout_{stem}/complete.json").exists() for stem in test):
            continue
        fold.mkdir(exist_ok=True)
        dataset = fold / "dataset/dataset.yaml"
        history_path = fold / "fit/results.csv"
        fitted = history_path.is_file() and len(history_path.read_text().splitlines()) == EPOCHS + 1
        if not fitted or not (fold / "fit/weights/last.pt").is_file():
            if args.rescore:
                raise FileNotFoundError(f"{fold}: missing a complete training run or checkpoint.")
            if not dataset.is_file():
                dataset = make_fold(fold, test, validation, frame_cutoff)
            YOLO(WEIGHTS).train(data=dataset, epochs=EPOCHS, patience=0, imgsz=416, batch=16,
                seed=0, deterministic=True, device=args.device, workers=0, degrees=180.0,
                flipud=0.5, fliplr=0.5, scale=0.4, project=fold, name="fit", exist_ok=True,
                plots=False, verbose=False)
        history = np.genfromtxt(history_path, delimiter=",", names=True)
        if len(np.atleast_1d(history)) != EPOCHS:
            raise RuntimeError(f"{fold}: expected a complete fixed-epoch training run.")
        model = YOLO(fold / "fit/weights/last.pt")
        for stem in test:
            destination = output / f"holdout_{stem}"
            destination.mkdir(exist_ok=True)
            score_frame(stem, destination, model, args.device)
            (destination / "complete.json").write_text(
                json.dumps(dict(test=stem, model_fold=name, validation=validation)), encoding="utf-8"
            )
            print(f"Completed held-out image {stem}", flush=True)


if __name__ == "__main__":
    main()
