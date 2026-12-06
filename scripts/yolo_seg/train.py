# -*- coding: utf-8 -*-
"""训练 YOLO11n-seg 幼苗实例分割模型"""
import argparse
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "dataset_by_image" / "dataset.yaml")
    parser.add_argument("--name", default="by_image")
    parser.add_argument("--project", type=Path, default=ROOT / "runs")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Missing dataset: {args.data}. Run prepare_dataset.py first.")
    model = YOLO(ROOT / "yolo11n-seg.pt")
    model.train(
        data=args.data.resolve(),
        project=args.project.resolve(),
        name=args.name,
        epochs=args.epochs,
        patience=50,
        imgsz=416,
        batch=16,
        seed=0,
        device=args.device,
        workers=args.workers,
        # 俯拍图像: 任意旋转/翻转均合理, 加强几何增强
        degrees=180.0,
        flipud=0.5,
        fliplr=0.5,
        scale=0.4,
        exist_ok=False,
    )


# Windows 上 DataLoader 多进程 worker 以 spawn 方式启动,
# 必须用 main 保护块, 否则子进程导入本模块时会重新触发训练
if __name__ == "__main__":
    main()
