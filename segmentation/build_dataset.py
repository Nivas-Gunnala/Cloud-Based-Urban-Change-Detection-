"""Rasterize xBD post-event building labels into 192px damage targets.

Source images, split CSVs, and annotation JSON are read-only. Generated target
PNG files and a self-contained manifest are written under training/artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "xbd_reduced"
OUTPUT = ROOT / "training/artifacts/full_segmentation_dataset"
CLASS_ID = {"no-damage": 1, "minor-damage": 2, "major-damage": 3, "destroyed": 4}
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def polygon_points(wkt: str) -> list[tuple[float, float]]:
    coordinates = wkt[wkt.find("((") + 2:wkt.rfind("))")]
    values = [float(value) for value in NUMBER.findall(coordinates)]
    if len(values) < 6 or len(values) % 2:
        return []
    return list(zip(values[0::2], values[1::2]))


def rasterize(label_path: Path, size: tuple[int, int]) -> np.ndarray:
    data = json.loads(label_path.read_text(encoding="utf-8"))
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    for feature in data.get("features", {}).get("xy", []):
        properties = feature.get("properties", {})
        if properties.get("feature_type") != "building":
            continue
        subtype = properties.get("subtype", "un-classified")
        class_id = CLASS_ID.get(subtype, 255)
        points = polygon_points(feature.get("wkt", ""))
        if points:
            draw.polygon(points, fill=class_id)
    resized = mask.resize((192, 192), Image.Resampling.NEAREST)
    return np.asarray(resized, dtype=np.uint8).copy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATASET)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    records = []
    skipped = []
    for split in ("train", "validation", "test"):
        split_path = args.dataset_root / f"{split}.csv"
        with split_path.open("r", newline="", encoding="utf-8-sig") as source:
            for row in csv.DictReader(source):
                event, pair_id = row["event"], str(row["pair_id"])
                pre_path = args.dataset_root / "images" / event / row["pre_image"]
                post_path = args.dataset_root / "images" / event / row["post_image"]
                label_path = args.dataset_root / "labels" / event / (Path(row["post_image"]).stem + ".json")
                if not (pre_path.is_file() and post_path.is_file() and label_path.is_file()):
                    skipped.append({"split": split, "event": event, "pair_id": pair_id,
                                    "missing": [str(p) for p in (pre_path, post_path, label_path) if not p.is_file()]})
                    continue
                with Image.open(post_path) as image:
                    size = image.size
                target_dir = args.output_dir / "targets" / split
                target_dir.mkdir(parents=True, exist_ok=True)
                target_path = target_dir / f"{event}_{pair_id}.png"
                Image.fromarray(rasterize(label_path, size), mode="L").save(target_path, optimize=True)
                records.append({"split": split, "event": event, "pair_id": pair_id,
                                "pre_path": str(pre_path), "post_path": str(post_path),
                                "target_path": str(target_path)})
                print(f"{split}: {event}_{pair_id} ({len(records)} total)", flush=True)
    manifest = args.output_dir / "manifest.csv"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (args.output_dir / "build_summary.json").write_text(
        json.dumps({"counts": {s: sum(r["split"] == s for r in records) for s in ("train", "validation", "test")},
                    "skipped": skipped, "target_size": [192, 192],
                    "class_ids": {"0": "background", **{str(v): k for k, v in CLASS_ID.items()}, "255": "un-classified/ignored"}},
                   indent=2), encoding="utf-8")
    print(f"Saved {len(records)} targets and {len(skipped)} skipped rows to {manifest}", flush=True)


if __name__ == "__main__":
    main()
