"""Build YOLO patches with all crops of a source photo assigned to one split."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import Polygon, box

ROOT = Path(__file__).resolve().parent
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))
from annotations import SEEDLING_IMAGES, load_annotation

SOURCE_SPLIT = {"726": "val", "803": "test"}
MIN_CLIP_AREA_PX = 50.0
MARGIN_FACTOR = 0.85


def poly_to_yolo_line(poly, x0, y0, w, h):
    """shapely Polygon -> YOLO seg 行 (class 0, 归一化坐标)"""
    pts = np.array(poly.exterior.coords[:-1], dtype=float)
    pts[:, 0] = (pts[:, 0] - x0) / w
    pts[:, 1] = (pts[:, 1] - y0) / h
    pts = np.clip(pts, 0.0, 1.0)
    if len(pts) < 3:
        return None
    coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in pts)
    return f"0 {coords}"


def build_patches(stem, split, output, *, source=None):
    if source is None:
        img, points_by_label, _, _, _ = load_annotation(stem)
    else:
        img, points_by_label = source
    W, H = img.size
    polys = {label: Polygon(points) for label, points in points_by_label.items()}
    manifest = []
    counts = Counter()

    cents = {lb: np.array([p.centroid.x, p.centroid.y]) for lb, p in polys.items()}
    labels = sorted(polys)
    # 相邻质心中位距离作为盆距估计
    dists = []
    for a in labels:
        dmin = min(np.linalg.norm(cents[a] - cents[b])
                   for b in labels if b != a)
        dists.append(dmin)
    pitch = float(np.median(dists))
    half = MARGIN_FACTOR * pitch

    for lb in labels:
        cx, cy = cents[lb]
        # patch 保持在图像内
        x0 = int(np.clip(cx - half, 0, W - 2 * half))
        y0 = int(np.clip(cy - half, 0, H - 2 * half))
        x1, y1 = int(x0 + 2 * half), int(y0 + 2 * half)
        crop_box = box(x0, y0, x1, y1)
        w, h = x1 - x0, y1 - y0

        lines = []
        for lb2, poly2 in polys.items():
            if not poly2.is_valid:
                poly2 = poly2.buffer(0)
            inter = poly2.intersection(crop_box)
            if inter.is_empty:
                continue
            parts = getattr(inter, "geoms", [inter])
            for part in parts:
                if part.geom_type != "Polygon" or part.area < MIN_CLIP_AREA_PX:
                    continue
                line = poly_to_yolo_line(part, x0, y0, w, h)
                if line:
                    lines.append(line)
        if not lines:
            continue

        name = f"{stem}_{lb}"
        img.crop((x0, y0, x1, y1)).save(output / "images" / split / f"{name}.jpg",
                                        quality=95)
        (output / "labels" / split / f"{name}.txt").write_text(
            "\n".join(lines), encoding="utf-8")
        counts[split] += 1
        manifest.append(f"{name},{split},{stem},{lb},{x0},{y0},{x1},{y1}")

    return manifest, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dataset_by_image")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for split in ("train", "val", "test"):
        (output / "images" / split).mkdir(parents=True)
        (output / "labels" / split).mkdir(parents=True)

    manifest = ["name,split,image,label,x0,y0,x1,y1"]
    counts = Counter()
    for stem in SEEDLING_IMAGES:
        lines, image_counts = build_patches(stem, SOURCE_SPLIT.get(stem, "train"), output)
        manifest.extend(lines)
        counts.update(image_counts)

    (output / "dataset_manifest.csv").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    (output / "dataset.yaml").write_text(
        "train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: seedling\n", encoding="utf-8"
    )
    print(dict(counts))


if __name__ == "__main__":
    main()
