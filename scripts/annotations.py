"""Load and validate the LabelMe annotations used by this project."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample"
SEEDLING_IMAGES = ("722", "724", "726", "728", "730", "801", "803", "805")
MATURE_IMAGE = "20261009-081713"
REF_MM = {stem: 50.0 for stem in (*SEEDLING_IMAGES, MATURE_IMAGE)}
REF_MM["730"] = 85.6
PLANT_LABELS = {f"c{c}r{r}" for c in range(1, 4) for r in range(1, 10)}
ROW4_LABELS = {f"c4r{r}" for r in range(5, 10)}


def load_annotation(stem, *, include_row4=False):
    annotation_path = SAMPLE / f"{stem}.json"
    data = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
    image_path = annotation_path.parent / data["imagePath"]
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    if image.size != (data["imageWidth"], data["imageHeight"]):
        raise ValueError(f"{stem}: image and annotation dimensions differ after EXIF correction")

    points_by_label = {}
    for shape in data["shapes"]:
        label = shape["label"].lower()
        if label in points_by_label:
            raise ValueError(f"{stem}: duplicate shape {label}")
        points = np.asarray(shape["points"], dtype=float)
        expected = "line" if label == "ref" else "polygon"
        min_points = 2 if label == "ref" else 3
        if (shape["shape_type"] != expected or points.ndim != 2 or points.shape[1] != 2
                or len(points) < min_points or not np.isfinite(points).all()):
            raise ValueError(f"{stem}: invalid {expected} for {label}")
        points_by_label[label] = points

    expected = PLANT_LABELS | {"ref"}
    if not expected <= points_by_label.keys() <= expected | ROW4_LABELS:
        raise ValueError(f"{stem}: missing standard plants or unexpected labels")
    if include_row4:
        if not ROW4_LABELS <= points_by_label.keys():
            raise ValueError(f"{stem}: missing fourth-row targets")
    else:
        points_by_label = {k: v for k, v in points_by_label.items() if k not in ROW4_LABELS}
    ref = points_by_label.pop("ref")
    ref_px = float(np.linalg.norm(np.diff(ref, axis=0), axis=1).sum())
    if ref_px <= 0:
        raise ValueError(f"{stem}: reference line has zero length")
    return image, points_by_label, ref, ref_px, REF_MM[stem] / ref_px


def shoelace_area(points):
    x, y = points.T
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
