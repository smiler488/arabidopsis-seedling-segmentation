"""Segment a full photograph and export source-coordinate masks and projected areas."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from shapely.geometry import Polygon, mapping
from ultralytics import YOLO


COLORS = ((0, 194, 141), (250, 183, 63), (63, 160, 250), (221, 90, 145), (157, 112, 225))


def read_scale(args, image_size):
    if args.ref_json is None:
        if args.ref_mm is not None:
            raise ValueError("--ref-mm requires --ref-json.")
        return args.mm_per_px
    if args.ref_mm is None or args.mm_per_px is not None:
        raise ValueError("Use --ref-json with --ref-mm, or supply --mm-per-px on its own.")
    annotation = json.loads(args.ref_json.read_text(encoding="utf-8-sig"))
    if (annotation["imageWidth"], annotation["imageHeight"]) != image_size:
        raise ValueError("The EXIF-oriented image dimensions differ from the reference annotation.")
    if Path(annotation["imagePath"]).name != args.image.name:
        raise ValueError("The reference annotation does not name the selected image.")
    references = [s for s in annotation["shapes"] if s["label"].strip().lower() == "ref"]
    if len(references) != 1 or references[0]["shape_type"] != "line":
        raise ValueError("The LabelMe file must contain exactly one line labelled ref.")
    points = np.asarray(references[0]["points"], dtype=float)
    if points.shape != (2, 2) or not np.isfinite(points).all():
        raise ValueError("Invalid reference line.")
    length = np.linalg.norm(points[1] - points[0])
    if length <= 0:
        raise ValueError("Reference line must have nonzero length.")
    return args.ref_mm / length


def tiled_windows(image, tile_size, stride):
    def starts(length):
        last = max(0, length - tile_size)
        return sorted(set([*range(0, last + 1, stride), last]))

    return [(x, y, min(x + tile_size, image.width), min(y + tile_size, image.height))
            for y in starts(image.height) for x in starts(image.width)]


def segment(model, image, args):
    candidates = []
    windows = tiled_windows(image, args.tile_size, args.stride)
    for start in range(0, len(windows), args.batch):
        batch = windows[start:start + args.batch]
        results = model.predict([image.crop(b) for b in batch], imgsz=416,
                                conf=args.confidence, device=args.device, verbose=False)
        for (x, y, X, Y), result in zip(batch, results):
            if result.masks is None:
                continue
            for xy, conf in zip(result.masks.xy, result.boxes.conf.cpu().numpy()):
                if len(xy) < 3:
                    continue
                polygon = Polygon(np.asarray(xy) + [x, y])
                if not polygon.is_valid:
                    polygon = polygon.buffer(0)
                if polygon.is_empty or polygon.area <= 10:
                    continue
                left, top, right, bottom = polygon.bounds
                if ((x > 0 and left <= x + 4) or (y > 0 and top <= y + 4)
                        or (X < image.width and right >= X - 4) or (Y < image.height and bottom >= Y - 4)):
                    continue
                candidates.append((polygon, float(conf)))

    retained = []
    for p, confidence in sorted(candidates, key=lambda pair: -pair[1]):
        for q, _ in retained:
            overlap = p.intersection(q).area
            if overlap / (p.area + q.area - overlap) > 0.40 or overlap / min(p.area, q.area) > 0.60:
                break
        else:
            retained.append((p, confidence))
    return retained, windows


def write_outputs(image, detections, windows, scale, args):
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    indexed = np.zeros((image.height, image.width), dtype=np.uint16)
    overlay = image.copy()
    outline = ImageDraw.Draw(overlay)
    instance_dir = output / "instances"
    instance_dir.mkdir()
    fields = ["instance_id", "confidence", "area_px2", "area_mm2"]
    records = []
    for index, (polygon, score) in enumerate(detections, start=1):
        mask = Image.new("L", image.size, 0)
        draw = ImageDraw.Draw(mask)
        color = COLORS[(index - 1) % len(COLORS)]
        for part in getattr(polygon, "geoms", (polygon,)):
            exterior = list(part.exterior.coords)
            draw.polygon(exterior, fill=255)
            outline.line(exterior, fill=color, width=3)
            for hole in part.interiors:
                draw.polygon(list(hole.coords), fill=0)
        selected = np.asarray(mask) > 0
        indexed[selected & (indexed == 0)] = index
        mask.save(instance_dir / f"{index:04d}.png")
        records.append(dict(instance_id=index, confidence=score, area_px2=polygon.area,
                            area_mm2=polygon.area * scale**2 if scale is not None else None,
                            geometry=mapping(polygon)))
    Image.fromarray(indexed).save(output / "instance_ids.png")
    overlay.save(output / "overlay.png")
    with (output / "areas.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    data = dict(image=args.image.name, checkpoint=args.weights.name, width=image.width, height=image.height,
                rotated_clockwise=args.rotate_clockwise, mm_per_px=scale, confidence=args.confidence,
                tile_size=args.tile_size, stride=args.stride, windows=windows, instances=records)
    (output / "predictions.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--tile-size", type=int, default=320)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--rotate-clockwise", action="store_true")
    parser.add_argument("--ref-json", type=Path)
    parser.add_argument("--ref-mm", type=float)
    parser.add_argument("--mm-per-px", type=float)
    args = parser.parse_args()
    if args.stride is None:
        args.stride = args.tile_size // 2
    if not (32 <= args.tile_size and 0 < args.stride <= args.tile_size - 8 and args.batch > 0
            and 0 < args.confidence <= 1):
        parser.error("Invalid tile, stride, batch or confidence.")
    if any(not np.isfinite(v) or v <= 0 for v in (args.mm_per_px, args.ref_mm) if v is not None):
        parser.error("Physical lengths and scales must be positive and finite.")
    if args.output.exists():
        parser.error("Specify a fresh output directory.")
    with Image.open(args.image) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    try:
        scale = read_scale(args, image.size)
    except ValueError as exc:
        parser.error(str(exc))
    if args.rotate_clockwise:
        image = image.transpose(Image.Transpose.ROTATE_270)
    detections, windows = segment(YOLO(args.weights), image, args)
    if len(detections) > np.iinfo(np.uint16).max:
        raise ValueError("Too many instances for the 16-bit mask.")
    write_outputs(image, detections, windows, scale, args)
    print(f"{args.image.name}: {len(detections)} detections across {len(windows)} tiles. Results: {args.output}")


if __name__ == "__main__":
    main()
