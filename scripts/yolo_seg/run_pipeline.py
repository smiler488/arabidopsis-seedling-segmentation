"""Run source-image segmentation, study scoring, and report generation."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from prepare_dataset import ROOT
from annotations import REF_MM, SAMPLE


PROJECT = ROOT.parent.parent


def run(script, *arguments):
    command = [sys.executable, str(ROOT / script), *(str(value) for value in arguments)]
    subprocess.run(command, cwd=PROJECT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--retrain", action="store_true",
                        help="Fit both folds from raw images and LabelMe outlines before scoring.")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.retrain:
        run("reviewer_validation.py", "--output", output, "--device", args.device)
    else:
        source = PROJECT / "results/reviewer_validation"
        shutil.copy2(source / "protocol.json", output)
        for name in ("A", "B"):
            for artifact in ("training_manifest.csv", "fit/args.yaml", "fit/results.csv", "fit/weights/last.pt"):
                copy = output / f"fold_{name}" / artifact
                copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / f"fold_{name}" / artifact, copy)
        run("reviewer_validation.py", "--output", output, "--device", args.device, "--rescore")

    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    for name, _, photos in protocol["folds"]:
        for stem in photos:
            ref_json = SAMPLE / f"{stem}.json"
            photo = SAMPLE / json.loads(ref_json.read_text(encoding="utf-8-sig"))["imagePath"]
            orientation = ["--rotate-clockwise"] if stem == "730" else []
            run("segment_image.py", photo, "--weights", output / f"fold_{name}/fit/weights/last.pt",
                "--output", output / "full_images" / stem, "--device", args.device,
                "--ref-json", ref_json, "--ref-mm", REF_MM[stem], *orientation)
    run("reviewer_report.py", "--output", output, "--report-only")
    print(f"Full-image outputs: {output / 'full_images'}")
    print(f"Study tables and figures: {output / 'submission'}")


if __name__ == "__main__":
    main()
