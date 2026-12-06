# -*- coding: utf-8 -*-
"""
评估训练好的模型:
1. val/test 集 mAP 指标
2. 测试集预测可视化 (GT vs 预测)
3. 预测面积 vs 人工标注面积的一致性 (R², RMSE, MAPE) —— 单位 mm²
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from PIL import Image
from shapely.geometry import Polygon
from ultralytics import YOLO

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).parent
PROJ = ROOT.parent
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))
from annotations import load_annotation
from ultralytics.data.utils import check_det_dataset


def as_polygon(geom):
    """buffer(0) 可能返回 MultiPolygon, 取面积最大的部分"""
    if geom.geom_type == "MultiPolygon":
        return max(geom.geoms, key=lambda g: g.area)
    return geom


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "dataset_by_image" / "dataset.yaml")
    parser.add_argument("--weights", type=Path, default=ROOT / "runs" / "by_image" / "weights" / "best.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "eval_by_image")
    args = parser.parse_args()
    dataset = check_det_dataset(str(args.data.resolve()), autodownload=False)
    test_dir = Path(dataset["test"])
    labels_dir = test_dir.parent.parent / "labels" / test_dir.name
    OUT = args.output.resolve()
    OUT.mkdir(parents=True, exist_ok=False)
    model = YOLO(args.weights.resolve())

    # ---- 1. 指标 (workers=0: Windows 下脚本无 main 保护时避免 spawn 死锁) ----
    print("== val split ==")
    mv = model.val(data=str(args.data.resolve()), imgsz=416, split="val", workers=0,
                   project=OUT, name="val_eval", exist_ok=True)
    print("== test split ==")
    mt = model.val(data=str(args.data.resolve()), imgsz=416, split="test", workers=0,
                   project=OUT, name="test_eval", exist_ok=True)

    metrics = pd.DataFrame([
        dict(split="val", box_mAP50=mv.box.map50, box_mAP5095=mv.box.map,
             mask_mAP50=mv.seg.map50, mask_mAP5095=mv.seg.map),
        dict(split="test", box_mAP50=mt.box.map50, box_mAP5095=mt.box.map,
             mask_mAP50=mt.seg.map50, mask_mAP5095=mt.seg.map),
    ])
    metrics.to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    print(metrics.to_string(index=False))

    # ---- 比例尺 (mm/px), 按源图像 ----
    # ---- 2+3. 测试集逐图预测: 可视化 + 面积配对 ----
    test_imgs = sorted(test_dir.glob("*.jpg"))
    mm_per_px = {stem: load_annotation(stem)[-1] for stem in {f.stem.rsplit("_", 1)[0] for f in test_imgs}}
    rows = []
    n_gt_total = n_pred_total = n_matched = 0

    plot_rows = max(1, math.ceil(len(test_imgs) / 6))
    fig_all, axes_all = plt.subplots(plot_rows, 6, figsize=(20, 3.4 * plot_rows), squeeze=False)
    axes_flat = list(axes_all.flat)

    for k, f in enumerate(test_imgs):
        stem_src = f.stem.rsplit("_", 1)[0]          # 例如 805_c1r9 -> 805
        scale = mm_per_px[stem_src]
        img = Image.open(f)
        w, h = img.size

        # GT 多边形
        gts = []
        for line in (labels_dir / f"{f.stem}.txt").read_text().splitlines():
            v = np.array(line.split()[1:], float).reshape(-1, 2) * [w, h]
            p = Polygon(v)
            if not p.is_valid:
                p = as_polygon(p.buffer(0))
            gts.append(p)

        # 预测
        res = model.predict(str(f), imgsz=416, conf=0.25, verbose=False)[0]
        preds = []
        if res.masks is not None:
            for xy in res.masks.xy:
                if len(xy) >= 3:
                    p = Polygon(xy)
                    if not p.is_valid:
                        p = as_polygon(p.buffer(0))
                    if p.geom_type == "Polygon" and p.area > 10:
                        preds.append(p)

        n_gt_total += len(gts)
        n_pred_total += len(preds)

        # IoU 贪心配对
        pairs = []
        for gi, g in enumerate(gts):
            for pi, p in enumerate(preds):
                inter = g.intersection(p).area
                union = g.union(p).area
                if union > 0 and inter / union > 0.3:
                    pairs.append((inter / union, gi, pi))
        pairs.sort(reverse=True)
        used_g, used_p = set(), set()
        for iou, gi, pi in pairs:
            if gi in used_g or pi in used_p:
                continue
            used_g.add(gi)
            used_p.add(pi)
            n_matched += 1
            rows.append(dict(patch=f.stem, source=stem_src, iou=iou,
                             gt_area_mm2=gts[gi].area * scale**2,
                             pred_area_mm2=preds[pi].area * scale**2))

        # 可视化
        if k < len(axes_flat):
            ax = axes_flat[k]
            ax.imshow(img)
            for g in gts:
                ax.add_patch(MplPolygon(np.array(g.exterior.coords), closed=True,
                                        fill=False, edgecolor="lime", lw=2))
            for p in preds:
                ax.add_patch(MplPolygon(np.array(p.exterior.coords), closed=True,
                                        fill=False, edgecolor="red", lw=1.2, ls="--"))
            ax.set_title(f.stem, fontsize=9)
            ax.axis("off")

    for ax in axes_flat[len(test_imgs):]:
        ax.axis("off")
    fig_all.suptitle("测试裁图：绿实线为人工标注，红虚线为 YOLO 预测", fontsize=14)
    fig_all.tight_layout(rect=[0, 0, 1, 0.97])
    fig_all.savefig(OUT / "test_predictions.png", dpi=130)
    plt.close(fig_all)

    dfm = pd.DataFrame(rows, columns=["patch", "source", "iou", "gt_area_mm2", "pred_area_mm2"])
    dfm.to_csv(OUT / "area_match.csv", index=False, encoding="utf-8-sig")

    counts = f"GT 实例: {n_gt_total}, 预测实例: {n_pred_total}, 配对成功: {n_matched}\n"
    if dfm.empty:
        (OUT / "eval_summary.txt").write_text(counts + "无匹配实例，面积一致性指标不可计算。\n", encoding="utf-8")
        print(counts)
        return

    x = dfm["gt_area_mm2"].values
    y = dfm["pred_area_mm2"].values
    ss_res = np.sum((y - x) ** 2)
    ss_tot = np.sum((x - x.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")          # 相对 1:1 线的 R²
    rmse = float(np.sqrt(np.mean((y - x) ** 2)))
    mape = float(np.mean(np.abs(y - x) / x) * 100)
    mean_iou = dfm["iou"].mean()

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(x, y, s=45, alpha=0.75, edgecolor="k", linewidth=0.5, zorder=3)
    lim = [0, max(x.max(), y.max()) * 1.08]
    ax.plot(lim, lim, "k--", lw=1.2, label="1:1 线")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("人工标注面积 (mm²)")
    ax.set_ylabel("YOLO 预测面积 (mm²)")
    ax.set_title(f"测试集面积一致性 (n={len(dfm)})\n"
                 f"R²={r2:.4f}  RMSE={rmse:.1f} mm²  MAPE={mape:.1f}%  平均IoU={mean_iou:.3f}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "area_agreement.png", dpi=150)
    plt.close(fig)

    summary = (f"GT 实例: {n_gt_total}, 预测实例: {n_pred_total}, 配对成功: {n_matched}\n"
               f"R2={r2:.4f}, RMSE={rmse:.2f} mm2, MAPE={mape:.2f}%, mean IoU={mean_iou:.4f}\n")
    (OUT / "eval_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
