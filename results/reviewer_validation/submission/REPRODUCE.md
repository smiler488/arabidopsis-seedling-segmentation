# Fourth-row within-tray validation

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

- torch 2.11.0+cu128
- torchvision 0.26.0+cu128
- ultralytics 8.4.129
- numpy 2.5.2
- scipy 1.18.1
- Pillow 12.3.0
- shapely 2.1.2
- matplotlib 3.11.1
