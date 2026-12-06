# Arabidopsis instance segmentation reproducibility

This repository reproduces a two-fold evaluation of YOLO11n-seg on fourth-row Arabidopsis plants imaged at eight time points. All photographs came from one tray. The evaluation holds out test photographs and fourth-row plants within that tray. Independent-tray performance was untested.

## Results

| Region | Reference observations | Predictions | Matched | Missed | Extra | Area MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| c4r5–c4r8 | 32 | 33 | 27 | 5 | 6 | 10.5 mm² |
| c4r9 annotated target | 8 | — | 6 | 2 | — | 4.7 mm² |

Primary-region MAPE was 18.7% and mean signed error (prediction minus reference) was +10.5 mm² among matched observations. All five unmatched primary references were repeated observations of one small plant (c4r7). Three had a partially overlapping prediction below the prespecified mask IoU threshold of 0.50. Because the other plant in c4r9 was unlabelled, unmatched predictions in that pot were left unscored. Counts describe repeated observations across dates.

- [Per-image results and figures](results/reviewer_validation/submission)
- [Unmatched reference observations](results/reviewer_validation/submission/Table_S3_unmatched_references.csv)
- [Recorded protocol, image hashes and scoring regions](results/reviewer_validation/protocol.json)

## Inputs and saved outputs

| Path | Contents |
| --- | --- |
| `data/sample/` | Eight source photographs and their LabelMe files, including the fourth-row annotations |
| `scripts/yolo_seg/` | Crop extraction, training, original-image scoring, reporting and the initial YOLO11n-seg checkpoint |
| `results/reviewer_validation/fold_A/`, `fold_B/` | Each fold's crop manifest, training configuration, history and final checkpoint |
| `results/reviewer_validation/holdout_*/` | Mask geometries, per-observation scores and date-to-fold assignments |
| `audit/` | Historical crop manifest and historical evaluation summary, provided to document the overlapping split |

The scale reference is 50 mm in each image, except image 730, for which it is 85.6 mm. Scoring coordinates use EXIF-corrected images and an additional clockwise rotation for image 730. In each fold the test photographs are held out in full. Pixels below the recorded cutoff are excluded before generating any training and validation crops.

| Fold | Training photographs | Validation photograph | Test photographs |
| --- | --- | --- | --- |
| A | 724, 728, 805 | 801 | 722, 726, 730, 803 |
| B | 722, 730, 803 | 726 | 724, 728, 801, 805 |

The historical crop-based test figures are included only as an audit record. They used 75 matched crop-level masks, with four reference masks and 15 predictions unmatched, and crops with shared source pixels occurred across subsets.

## Run the analysis

Run from the repository root using Python 3.14.3. The published run used an NVIDIA RTX 4060 Laptop GPU and PyTorch 2.11.0 with CUDA 12.8. The commands below use that PyTorch wheel index. Use equivalent CPU wheels for CPU-only use.

```sh
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Regenerate tables and figures from the saved results:

```sh
python scripts/yolo_seg/reviewer_report.py --report-only
```

Rerun sliding-window inference and original-image matching using the supplied final checkpoints:

```sh
python scripts/yolo_seg/reviewer_validation.py --rescore
python scripts/yolo_seg/reviewer_report.py --report-only
```

Retrain both folds from the supplied images and initial checkpoint in a new output directory:

```sh
python scripts/yolo_seg/reviewer_validation.py --output results/retrained_row4
python scripts/yolo_seg/reviewer_report.py --output results/retrained_row4 --report-only
```

For CPU inference or training, append `--device cpu` to the validation command. Numerical values can vary with the software build and hardware. To recompute the manually annotated first-three-row areas for the eight source images, run `python scripts/process_seedlings.py`.

## License and attribution

Project source code is released under the [GNU Affero General Public License, version 3](LICENSE). The YOLO11n-seg initialization and the implementation used for training are from [Ultralytics](https://github.com/ultralytics/ultralytics). The reference photos and LabelMe annotations are included as study inputs for checking and reproducing the analysis.
