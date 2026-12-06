"""Rebuild the historical crop dataset from LabelMe source files and the old manifest."""
import argparse
import csv
from pathlib import Path

from shapely.geometry import Polygon, box

from prepare_dataset import ROOT, MIN_CLIP_AREA_PX, poly_to_yolo_line
from annotations import load_annotation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "dataset_manifest.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.manifest.open(encoding="utf-8-sig", newline="") as file:
        entries = list(csv.DictReader(file))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            (output / kind / split).mkdir(parents=True)
    sources = {}
    for row in entries:
        split, stem, name = row["split"], row["image"], row["name"]
        if stem not in sources:
            image, points, _, _, _ = load_annotation(stem)
            polygons = []
            for xy in points.values():
                polygon = Polygon(xy)
                polygons.append(polygon if polygon.is_valid else polygon.buffer(0))
            sources[stem] = image, polygons
        image, polygons = sources[stem]
        x, y, X, Y = [int(row[key]) for key in ("x0", "y0", "x1", "y1")]
        clip = box(x, y, X, Y)
        labels = []
        for polygon in polygons:
            intersection = polygon.intersection(clip)
            for part in getattr(intersection, "geoms", (intersection,)):
                if part.geom_type == "Polygon" and part.area >= MIN_CLIP_AREA_PX:
                    line = poly_to_yolo_line(part, x, y, X-x, Y-y)
                    if line:
                        labels.append(line)
        image.crop((x, y, X, Y)).save(output / "images" / split / f"{name}.jpg", quality=95)
        (output / "labels" / split / f"{name}.txt").write_text("\n".join(labels), encoding="utf-8")
    (output / "dataset.yaml").write_text(
        "train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: seedling\n", encoding="utf-8"
    )
    print(f"Rebuilt {len(entries)} historical crops at {output}")


if __name__ == "__main__":
    main()
