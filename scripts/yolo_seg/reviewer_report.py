"""Build the tables and figures for the revision from completed held-out folds."""
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from shapely.geometry import shape

from reviewer_validation import FOLDS, ROOT, SAMPLE, SEEDLING_IMAGES, WEIGHTS, frame, save_csv


def draw_geometry(ax, geom, **style):
    for polygon in getattr(geom, "geoms", [geom]):
        ax.plot(*polygon.exterior.xy, **style)


def overview(output, figures, *, protocol_only=False):
    fig, axes = plt.subplots(4, 2, figsize=(11.4, 9.2), layout="constrained")
    for ax, stem in zip(axes.flat, SEEDLING_IMAGES):
        image, _, _, regions, cutoff = frame(stem)
        primary, partial = regions
        ax.imshow(image)
        draw_geometry(ax, primary, color="#61d8fb", lw=1.5)
        draw_geometry(ax, partial, color="#dcb8ff", lw=1.2, ls="--")
        x, y, X, Y = primary.union(partial).bounds
        if protocol_only:
            ax.axhspan(0, cutoff, color="#4cf1bf", alpha=0.18)
            ax.axhline(cutoff, color="#73edbf", lw=1.3, ls="--")
            ax.set_xlim(0, image.width)
            ax.set_ylim(image.height, 0)
            ax.set_title(stem, loc="left", fontweight="bold", fontsize=10)
        else:
            data = json.loads((output / f"holdout_{stem}/geometry.json").read_text(encoding="utf-8"))
            for item in data["objects"]:
                if item["role"] == "reference":
                    color = "#ffffff" if item["status"] == "matched" else "#ffce5b"
                    draw_geometry(ax, shape(item["geometry"]), c=color, lw=1.0)
                else:
                    color = {"matched": "#72f498", "extra": "#ff6482", "unscored": "#dcb8ff"}[item["status"]]
                    draw_geometry(ax, shape(item["geometry"]), c=color, lw=0.9, ls="--")
            ax.set_xlim(x - (X - x) * .08, X + (X - x) * .08)
            ax.set_ylim(Y + (Y - y) * .28, y - (Y - y) * .30)
            counts = {status: sum(o["status"] == status and o["group"] == "primary" and
                      (o["role"] == "reference" or status == "extra") for o in data["objects"])
                      for status in ("matched", "missed", "extra")}
            ax.set_title(f'{stem}  |  {counts["matched"]} matched, {counts["missed"]} missed, '
                         f'{counts["extra"]} extra', loc="left", fontsize=10, fontweight="bold")
        ax.axis("off")
    if protocol_only:
        legend = [("#73edbf", "--", "Training-image cutoff"), ("#61d8fb", "-", "Primary scoring area"),
                  ("#dcb8ff", "--", "Partially annotated pot")]
        name = "Fig_S1_exclusion_and_scoring_regions"
    else:
        legend = [("#777777", "-", "Matched reference (white)"), ("#d7a118", "-", "Missed reference"),
                  ("#2a9d59", "--", "Matched prediction"), ("#ce3855", "--", "Extra prediction"),
                  ("#7956a3", "--", "Partially annotated pot / unscored prediction"),
                  ("#1798c0", "-", "Primary scoring area")]
        name = "Fig_S2_heldout_predictions"
    fig.legend(handles=[Line2D([0], [0], c=color, ls=ls, label=title) for color, ls, title in legend],
               loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.savefig(figures / (name + ".png"), dpi=250, facecolor="white")
    plt.close(fig)


def metrics(rows, group, date):
    selected = [r for r in rows if r["group"] == group and (date == "All" or r["date"] == date)]
    matched = [r for r in selected if r["status"] == "matched"]
    error = np.array([float(r["predicted_mm2"])-float(r["reference_mm2"]) for r in matched])
    count = len(matched)
    missed = sum(r["status"] == "missed" for r in selected)
    extra = sum(r["status"] == "extra" for r in selected)
    actual = count + missed
    predicted = count + extra
    return dict(image=date, reference=actual, predicted=predicted if group == "primary" else None,
                matched=count, missed=missed, extra=extra if group == "primary" else None,
                precision=predicted and count/predicted if group == "primary" and predicted else None,
                recall=count/actual, area_mae_mm2=float(np.abs(error).mean()) if count else None,
                area_bias_mm2=float(error.mean()) if count else None,
                area_mape_pct=float(np.mean([abs(e) / float(r["reference_mm2"]) * 100
                                             for e, r in zip(error, matched)])) if count else None,
                mean_mask_iou=float(np.mean([float(r["iou"]) for r in matched])) if count else None)


def performance(rows, figs):
    data = [r for r in rows if r["group"] == "primary" and r["status"] == "matched"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    x = np.arange(len(SEEDLING_IMAGES))
    sums = [metrics(rows, "primary", s) for s in SEEDLING_IMAGES]
    hit = np.array([r["matched"] for r in sums])
    miss = [r["missed"] for r in sums]
    extra = [r["extra"] for r in sums]
    ax.bar(x - .19, hit, width=.32, color="#227a58", label="Matched")
    ax.bar(x - .19, miss, bottom=hit, width=.32, color="#d5a641", label="Missed")
    ax.bar(x + .19, hit, width=.32, color="#227a58")
    ax.bar(x + .19, extra, bottom=hit, width=.32, color="#9a4770", label="Extra")
    ax.set(xlabel="Held-out image", ylabel="Number of observations", xticks=x, xticklabels=SEEDLING_IMAGES)
    ax.set_ylim(0, max(4, max(r["predicted"] for r in sums))+1)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("A   Reference (left) and predicted (right)", loc="left", fontsize=11)
    bx.set(xlabel="Manual projected area (mm²)", ylabel="Predicted projected area (mm²)")
    bx.set_title("B   Matched observations", loc="left", fontsize=11)
    if data:
        ref = [float(r["reference_mm2"]) for r in data]
        pred = [float(r["predicted_mm2"]) for r in data]
        limit = max(ref + pred) * 1.07
        bx.plot([0,limit],[0,limit], color="#777777", ls="--", lw=1)
        bx.scatter(ref, pred, color="#236a9c", edgecolors="white", linewidth=.6, s=35)
        bx.set(xlim=(0,limit),ylim=(0,limit),aspect="equal")
    else:
        bx.text(.5,.5,"No matched observations",transform=bx.transAxes,ha="center")
    for axis in (ax,bx):
        axis.grid(axis="y", alpha=.18)
        axis.set_axisbelow(True)
        axis.spines[["top","right"]].set_visible(False)
    fig.savefig(figs / "Fig_S3_detection_and_area.png",dpi=300,facecolor="white")
    plt.close(fig)


def table_text(rows):
    def display(value, decimals=1):
        return "—" if value is None else f"{value:.{decimals}f}"
    out = ["| Held-out image | Reference | Predictions | Matched | Missed | Extra | Area MAE (mm²) | Mean signed error (mm²) | MAPE (%) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        out.append("| " + " | ".join(str(r[k]) for k in ("image","reference","predicted","matched","missed","extra"))
                   + " | " + " | ".join(display(r[k]) for k in ("area_mae_mm2","area_bias_mm2","area_mape_pct")) + " |")
    return "\n".join(out)


def failure_cases(output):
    cases = []
    for date in SEEDLING_IMAGES:
        data = json.loads((output / f"holdout_{date}/geometry.json").read_text(encoding="utf-8"))
        extras = [shape(o["geometry"]) for o in data["objects"]
                  if o["group"] == "primary" and o["role"] == "prediction" and o["status"] == "extra"]
        for item in data["objects"]:
            if item["group"] != "primary" or item["role"] != "reference" or item["status"] != "missed":
                continue
            target = shape(item["geometry"])
            overlaps = [target.intersection(p).area for p in extras]
            best = max((area / (target.area + p.area - area) for area, p in zip(overlaps, extras)),
                       default=0.0)
            cases.append(dict(image=date, plant=item["label"], reference_mm2=target.area * data["mm_per_px"]**2,
                              extra_predictions_in_image=len(extras), max_iou_with_extra_prediction=best))
    return cases


def write_response(deliverables, primary, partial, failures, repository=None):
    p, q = primary[-1], partial[-1]
    area = (f"For the {p['matched']} matched observations, the area MAE was "
            f"{p['area_mae_mm2']:.1f} mm², the mean signed error (prediction minus reference) was "
            f"{p['area_bias_mm2']:+.1f} mm², and MAPE was {p['area_mape_pct']:.1f}%."
            if p["matched"] else "Area error could not be estimated because no observations met the matching criterion.")
    statement = (
        f"In the primary region (c4r5–c4r8), {p['matched']} of {p['reference']} reference "
        f"observations matched a prediction. There were {p['predicted']} predictions, including "
        f"{p['extra']} extra predictions, and {p['missed']} missed reference observations. {area}"
    )
    partial_statement = (f"The annotated target in c4r9 was matched in {q['matched']} of {q['reference']} images. "
                         "Unmatched predictions in that pot were left unscored because a second plant was unannotated.")
    failure_text = ""
    failure_labels = {r["plant"] for r in failures}
    if failures and len(failure_labels) == 1:
        areas = [r["reference_mm2"] for r in failures]
        examples = [f"{r['image']}: {r['max_iou_with_extra_prediction']:.3f}"
                    for r in failures if r["max_iou_with_extra_prediction"] > 0]
        failure_text = (f"All {len(failures)} unmatched reference observations came from the same plant "
                        f"({next(iter(failure_labels))}), whose manual projected areas in those images ranged "
                        f"from {min(areas):.1f} to {max(areas):.1f} mm².")
        if examples:
            failure_text += (f" In {len(examples)} of these images, an unmatched prediction partly overlapped "
                             f"the reference below the prespecified IoU threshold of 0.50 "
                             f"({', '.join(examples)}). All observations were retained in the primary analysis.")
    availability = (
        f"The original photographs, LabelMe annotations, partition manifests, analysis scripts and model "
        f"checkpoints are publicly available in the [versioned reproducibility repository]({repository})."
        if repository else
        "The accompanying reproducibility archive contains the original photographs, LabelMe annotations, "
        "partition manifests, analysis scripts and model checkpoints."
    )
    partial_rows = ["| Held-out image | Reference observations | Matched | Unmatched reference | Area MAE (mm²) |",
                    "|---|---:|---:|---:|---:|"]
    for row in partial:
        mae = row["area_mae_mm2"]
        partial_rows.append(
            f"| {row['image']} | {row['reference']} | {row['matched']} | {row['missed']} | "
            + (f"{mae:.1f}" if mae is not None else "—") + " |"
        )
    partial_table = "\n".join(partial_rows)
    text = f"""# Reviewer response and manuscript text

## Response to the reviewer, lines 208–230

Thank you for pointing out the overlap between the original crop-based subsets. We confirmed that the allocation by crop centre produced 56 overlapping training–validation crop pairs and 56 overlapping validation–test crop pairs. Nine training crops contained annotated fragments of neighbouring validation plants. The original area errors were conditional on 75 matched crop-level masks and omitted four unmatched reference masks and 15 unmatched predictions. We have replaced these estimates in the revised validation results.

We performed a within-tray evaluation that held out both imaging dates and fourth-row plants. The eight photographs were assigned to two alternating chronological groups, each tested by a model trained on photographs from the other group. No crop from a test photograph was used in its fold's training or validation. We also excluded the fourth-row region from all training and validation photographs. Predictions from overlapping inference windows were mapped back to the held-out source photograph and deduplicated before matching against the manual outlines.

{statement} {failure_text} {partial_statement} Table S1 gives the counts and errors for each held-out photograph, and Table S2 documents the partially annotated pot. {availability}

The photographs were acquired from a single tray, and no separate tray or independent imaging series was available for external validation. We therefore describe this analysis as within-tray validation of held-out plants and imaging dates. We have limited the interpretation of the model to exploratory support for manual measurements.

## Replacement Methods text

We assigned the eight photographs to two alternating chronological groups for grouped two-fold evaluation. Fold A tested images 722, 726, 730 and 803, trained on 724, 728 and 805, and monitored validation on 801. Fold B tested 724, 728, 801 and 805, trained on 722, 730 and 803, and monitored validation on 726. Before extracting crops for training and validation, the images were truncated above the fourth row using the recorded image-specific cutoff. The model was initialized from the same YOLO11n-seg pretrained checkpoint in each fold and fit for 100 epochs with the final-epoch weights used for testing. The input size was 416 pixels, batch size was 16, and the random seed was 0.

For the held-out photograph, we applied sliding-window inference around the fourth row with a confidence threshold of 0.25. Window size was 1.7 times the mean pot width estimated from the five-pot strip, with a stride of half the window size and an additional vertically centred pass. We excluded candidate masks within four pixels of a window edge and deduplicated the remaining masks in source-image coordinates, using descending confidence and suppression at mask IoU > 0.40 or intersection divided by the smaller mask area > 0.60. Predicted masks were assigned to prespecified regions by their centroids. We matched predictions and reference polygons one-to-one at mask IoU ≥ 0.50, maximizing the number of matches and then total IoU. Projected areas were calculated from polygon areas and converted to mm² using the squared image-specific scale. Manual projected outlines include inferred boundaries where leaf tissue was partly occluded.

The primary region comprised c4r5–c4r8. We counted unmatched reference outlines as missed observations and unmatched predictions in that region as extra predictions. For c4r9, only one of the two plants was annotated across the series. We report matching and area error for the annotated target separately and leave other predictions in that pot unscored. Area MAE, MAPE and mean signed error use matched observations only. The pooled counts describe repeated observations of the same plants across eight dates.

## Replacement Results text

{statement} {failure_text} {partial_statement} These results characterize within-tray transfer to previously withheld plants and photographs. The main biological measurements were obtained from the manual outlines.

## Supplementary Table S1. Fourth-row detection and area error by held-out photograph

{table_text(primary)}

The pooled row counts 32 observations of four plants across eight photographs. Prediction, match, missed and extra counts refer to deduplicated original-image masks in the primary scoring region. Area MAE, signed error and MAPE use matched observations only. Positive signed error indicates overestimation. An em dash denotes an undefined metric.

## Supplementary Table S2. Target-only results for c4r9

{partial_table}

This table contains eight repeated observations of the same annotated plant. Predictions without a match in this pot are unscored. Precision and extra-detection counts are undefined for this partially annotated pot.

## Figure captions

**Figure S1. Fourth-row exclusion and scoring regions.** Each test photograph was withheld in its entirety in the corresponding fold. The mint dashed line marks the cutoff applied when a photograph is used for training or validation in the other fold. The blue outline defines the primary fourth-row scoring region. The dashed purple outline identifies the partially annotated c4r9 pot.

**Figure S2. Instance masks on the held-out photographs.** The panels show the fourth-row scoring regions in source-image coordinates. Matched references are shown in white and missed references in amber. Dashed green and pink outlines show matched and extra predictions, respectively. The c4r9 region and unscored predictions are shown with dashed purple outlines. Panel counts refer to the primary region only.

**Figure S3. Detection counts and agreement in projected area.** (A) The left bar for each date represents the manual count and the right bar the predicted count after deduplication. The bars distinguish matched, missed and extra detections in the primary region. (B) Predicted and manual projected areas for matched observations only. The dashed line indicates equality.

## Data availability

{availability} The repository includes an end-to-end entry point for full-image segmentation, instance-mask and area export, and the prespecified validation. Readers can regenerate the figures and tables, retrain both folds from the source photographs and annotations, or rebuild the historical crop evaluation for audit. The README provides the commands and software versions.
"""
    (deliverables / "reviewer_response_and_manuscript.md").write_text(text, encoding="utf-8")
    letter = text.split("## Response to the reviewer, lines 208–230\n\n", 1)[1].split("\n## Replacement Methods", 1)[0]
    (deliverables / "reviewer_letter.md").write_text(
        "## Response to the reviewer, lines 208–230\n\n" + letter.rstrip() + "\n", encoding="utf-8"
    )


def write_readme(deliverables):
    import importlib.metadata as metadata

    packages = ["torch","torchvision","ultralytics","numpy","scipy","Pillow","shapely","matplotlib"]
    versions = "\n".join(f"- {p} {metadata.version(p)}" for p in packages)
    (deliverables / "REPRODUCE.md").write_text(f"""# Fourth-row within-tray validation

Unpack the archive and run commands from its root. The original eight LabelMe JSON files and their images are included. The reference length is 50 mm for every image except 730, which uses 85.6 mm. `protocol.json` records the hashes and test settings.

Saved predictions are under `results/reviewer_validation/holdout_*/`, and the training manifests and final checkpoints are in `results/reviewer_validation/fold_*/`. The `geometry.json` coordinates use the EXIF-corrected image, with an additional clockwise rotation for image 730. The CSV files record the two scoring regions separately.

Generate the published tables and figures from the saved outputs:

```powershell
py -3.14 scripts/yolo_seg/reviewer_report.py --report-only
```

To retrain and re-evaluate from the supplied images and annotations, select a fresh result directory:

```powershell
py -3.14 scripts/yolo_seg/reviewer_validation.py --output results/retrained_row4
py -3.14 scripts/yolo_seg/reviewer_report.py --output results/retrained_row4
```

To rerun only scoring with the supplied checkpoints, use `py -3.14 scripts/yolo_seg/reviewer_validation.py --rescore`. For full-image segmentation together with study scoring and tables, use `py -3.14 scripts/yolo_seg/run_pipeline.py --output results/full_pipeline`. Add `--retrain` and choose a fresh output directory to train from source data first. The training command uses CUDA device 0 by default. Set `--device cpu` for CPU execution. Numerical differences across software and hardware can occur.

## Environment used

{versions}
""", encoding="utf-8")


def package(output, deliverables):
    root = ROOT.parent.parent
    with ZipFile(deliverables / "reproducibility_bundle.zip", "w", compression=ZIP_DEFLATED, compresslevel=3) as bundle:
        for stem in SEEDLING_IMAGES:
            for p in SAMPLE.glob(f"{stem}.*"):
                bundle.write(p, p.relative_to(root))
        for p in (ROOT.parent / "annotations.py", ROOT.parent / "process_seedlings.py",
                  ROOT / "prepare_dataset.py", WEIGHTS, ROOT / "train.py", ROOT / "evaluate.py",
                  ROOT / "segment_image.py", ROOT / "run_pipeline.py", ROOT / "reviewer_validation.py",
                  Path(__file__)):
            bundle.write(p, p.resolve().relative_to(root))
        for stem in SEEDLING_IMAGES:
            fold = output / f"holdout_{stem}"
            for name in ("complete.json","geometry.json","detections.csv"):
                bundle.write(fold / name, f"results/reviewer_validation/holdout_{stem}/{name}")
        for label, _, _ in FOLDS:
            for name in ("training_manifest.csv","fit/results.csv","fit/args.yaml","fit/weights/last.pt"):
                bundle.write(output / f"fold_{label}" / name, f"results/reviewer_validation/fold_{label}/{name}")
        bundle.write(output / "protocol.json", "results/reviewer_validation/protocol.json")
        for p in deliverables.iterdir():
            if p.suffix != ".zip":
                bundle.write(p, f"results/reviewer_validation/submission/{p.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT.parent.parent / "results/reviewer_validation")
    parser.add_argument("--protocol-figure-only", action="store_true")
    parser.add_argument("--report-only", action="store_true",
                        help="Generate results only, without an editorial draft or archive.")
    parser.add_argument("--repository", help="Versioned repository URL for the local reviewer reply.")
    args = parser.parse_args()
    output = args.output.resolve()
    deliverables = output / "submission"
    deliverables.mkdir(parents=True,exist_ok=True)
    overview(output, deliverables, protocol_only=True)
    if args.protocol_figure_only:
        return
    rows = []
    for stem in SEEDLING_IMAGES:
        fold = output / f"holdout_{stem}"
        assert (fold / "complete.json").is_file(), stem
        with (fold / "detections.csv").open(encoding="utf-8-sig",newline="") as file:
            rows.extend(csv.DictReader(file))
    primary = [metrics(rows, "primary", s) for s in (*SEEDLING_IMAGES,"All")]
    partial = [metrics(rows, "partial", s) for s in (*SEEDLING_IMAGES,"All")]
    assert primary[-1]["reference"] == 32 and partial[-1]["reference"] == 8
    save_csv(deliverables / "Table_S1_row4_primary.csv",primary)
    save_csv(deliverables / "Table_S2_c4r9_target_only.csv",partial)
    save_csv(deliverables / "row4_observations.csv",rows)
    failures = failure_cases(output)
    save_csv(deliverables / "Table_S3_unmatched_references.csv", failures,
             ["image", "plant", "reference_mm2", "extra_predictions_in_image", "max_iou_with_extra_prediction"])
    overview(output, deliverables)
    performance(rows, deliverables)
    print(table_text(primary))
    if not args.report_only:
        write_response(deliverables, primary, partial, failures, args.repository)
        write_readme(deliverables)
        package(output, deliverables)


if __name__ == "__main__":
    main()
