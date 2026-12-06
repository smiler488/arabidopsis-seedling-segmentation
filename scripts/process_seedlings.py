# -*- coding: utf-8 -*-
"""
幼苗提取与面积统计
- 读取 sample/ 下的图像与 labelme 标注
- 用 ref 标尺线计算比例尺 (730 图为 85.6 mm, 其余为 50.0 mm)
- 生成每张图的提取示意图 (原图+标注轮廓+ref, 以及抠出的幼苗)
- 计算每株幼苗面积, 并按样品 (1-9) 汇总 mean ± SE (n=3 重复)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from PIL import Image, ImageDraw

from annotations import REF_MM, ROOT, SEEDLING_IMAGES, load_annotation, shoelace_area

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

def main():
    parser = argparse.ArgumentParser(description="Measure the eight annotated seedling frames.")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "manual")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    records = []

    for stem in SEEDLING_IMAGES:
        img, polys, ref_shape, ref_px, mm_per_px = load_annotation(stem)
        W, H = img.size
        ref_mm = REF_MM[stem]

        # ---- 面积计算 ----
        for label, pts in sorted(polys.items()):
            area_px = shoelace_area(pts)
            area_mm2 = area_px * mm_per_px**2
            # label 形如 c2r5
            c = int(label[1])
            r = int(label[3])
            records.append(dict(image=stem, label=label, c=c, r=r,
                                area_px=area_px, area_mm2=area_mm2,
                                area_cm2=area_mm2 / 100.0,
                                mm_per_px=mm_per_px, ref_px=ref_px, ref_mm=ref_mm))

        # ---- 提取示意图 ----
        # 抠图: 多边形内保留原像素, 其余置白
        mask = Image.new("L", (W, H), 0)
        md = ImageDraw.Draw(mask)
        for pts in polys.values():
            md.polygon([tuple(p) for p in pts], fill=255)
        white = Image.new("RGB", (W, H), (255, 255, 255))
        extracted = Image.composite(img, white, mask)

        landscape = W >= H
        if landscape:
            fig, axes = plt.subplots(2, 1, figsize=(14, 2 * 14 * H / W + 1.2))
        else:
            fig, axes = plt.subplots(1, 2, figsize=(2 * 8 * W / H + 1.0, 8))

        ax0, ax1 = axes
        ax0.imshow(img)
        cmap = plt.cm.tab10
        for label, pts in sorted(polys.items()):
            color = cmap((int(label[3]) - 1) % 10)
            patch = MplPolygon(pts, closed=True, fill=True, facecolor=color,
                               alpha=0.35, edgecolor=color, linewidth=1.2)
            ax0.add_patch(patch)
            cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
            ax0.annotate(label, (cx, cy), color="yellow", fontsize=7,
                         ha="center", va="center",
                         path_effects=None, weight="bold")
        # ref 线
        ax0.plot(ref_shape[:, 0], ref_shape[:, 1], color="red", linewidth=3)
        rx, ry = ref_shape.mean(axis=0)
        ax0.annotate(f"ref = {ref_mm:.1f} mm ({ref_px:.0f} px)",
                     (rx, ry), xytext=(0, -18), textcoords="offset points",
                     color="red", fontsize=11, ha="center", weight="bold")
        ax0.set_title(f"{stem}  原图 + 标注 (比例尺 {mm_per_px:.4f} mm/px)", fontsize=13)
        ax0.axis("off")

        ax1.imshow(extracted)
        for label, pts in sorted(polys.items()):
            color = cmap((int(label[3]) - 1) % 10)
            patch = MplPolygon(pts, closed=True, fill=False,
                               edgecolor=color, linewidth=1.0)
            ax1.add_patch(patch)
            cx, cy = pts[:, 0].mean(), pts[:, 1].min()
            ax1.annotate(label, (cx, cy), xytext=(0, -4), textcoords="offset points",
                         color="black", fontsize=7, ha="center", va="bottom")
        ax1.plot(ref_shape[:, 0], ref_shape[:, 1], color="red", linewidth=3)
        ax1.annotate(f"ref = {ref_mm:.1f} mm", (rx, ry), xytext=(0, -18),
                     textcoords="offset points", color="red", fontsize=11,
                     ha="center", weight="bold")
        ax1.set_title(f"{stem}  幼苗提取结果", fontsize=13)
        ax1.axis("off")

        fig.tight_layout()
        fig.savefig(out / f"{stem}_extraction.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"{stem}: ref {ref_px:.1f}px = {ref_mm}mm -> {mm_per_px:.5f} mm/px, {len(polys)} seedlings")

    df = pd.DataFrame.from_records(records)
    df = df.sort_values(["image", "r", "c"]).reset_index(drop=True)
    df.to_csv(out / "seedling_areas.csv", index=False, encoding="utf-8-sig")

    # ---- 按样品汇总: 样品编号取 1-9 的维度 (r), 3 个重复 (c) ----
    g = df.groupby(["image", "r"])["area_mm2"]
    summary = g.agg(n="count", mean="mean", sd="std").reset_index()
    summary["se"] = summary["sd"] / np.sqrt(summary["n"])
    summary["mean±SE (mm²)"] = summary.apply(
        lambda x: f"{x['mean']:.1f} ± {x['se']:.1f}", axis=1)
    summary.rename(columns={"r": "sample"}, inplace=True)
    summary.to_csv(out / "seedling_area_summary.csv", index=False, encoding="utf-8-sig")

    # 宽表: 行=样品, 列=图像, 值=mean±SE
    wide = summary.pivot(index="sample", columns="image", values="mean±SE (mm²)")
    wide.to_csv(out / "seedling_area_summary_wide.csv", encoding="utf-8-sig")

    # ---- 生长曲线图: 每个样品 mean±SE 随日期变化 ----
    fig, ax = plt.subplots(figsize=(10, 6))
    images = sorted(df["image"].unique())
    x = np.arange(len(images))
    cmap = plt.cm.tab10
    for r in sorted(summary["sample"].unique()):
        sub = summary[summary["sample"] == r].set_index("image").reindex(images)
        ax.errorbar(x, sub["mean"], yerr=sub["se"], marker="o", capsize=3,
                    label=f"样品 {r}", color=cmap((r - 1) % 10))
    ax.set_xticks(x)
    ax.set_xticklabels(images)
    ax.set_xlabel("图像 (日期)")
    ax.set_ylabel("幼苗投影面积 (mm²)")
    ax.set_title("各样品幼苗面积 mean ± SE (n=3)")
    ax.legend(ncol=3, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "area_growth_curve.png", dpi=150)
    plt.close(fig)

    print("\n=== 汇总 (mean ± SE, mm²) ===")
    print(wide.to_string())


if __name__ == "__main__":
    main()
