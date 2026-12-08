"""Evaluate the saved five-class Siamese U-Net on an xBD mask split."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from segmentation.model import load_segmentation_model


CHECKPOINT = ROOT / "xbd_reduced50/siamese_unet/best_xbd_siamese_unet.pth"
MANIFEST = ROOT / "xbd_reduced50/siamese_unet/scene_manifest_192px_tr256_ev64.csv"
TARGET_ROOT = ROOT / "xbd_reduced50/siamese_unet/targets_192px_tr256_ev64"
LABELS = ("background", "no-damage", "minor-damage", "major-damage", "destroyed")
MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)


def tensor_image(path: Path, normalization: str) -> torch.Tensor:
    with Image.open(path) as source:
        image = source.convert("RGB").resize((192, 192), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    if normalization == "imagenet":
        array = (array - MEAN) / STD
    return torch.from_numpy(array.copy()).permute(2, 0, 1)


def evaluate(split: str, normalization: str, fusion_mode: str,
             checkpoint: Path = CHECKPOINT, manifest: Path = MANIFEST,
             target_root: Path = TARGET_ROOT) -> dict:
    rows = [r for r in csv.DictReader(manifest.open("r", encoding="utf-8-sig"))
            if r["split"].strip().lower() == split]
    if not rows:
        raise ValueError(f"No rows in {split} split")
    device = torch.device("cpu")
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    model = load_segmentation_model(checkpoint, device)
    for fusion in (model.fuse1, model.fuse2, model.fuse3, model.fuse4):
        fusion.mode = fusion_mode
    matrix = np.zeros((5, 5), dtype=np.int64)
    pixel_count = 0
    for row in rows:
        pre = tensor_image(Path(row["pre_path"]), normalization).unsqueeze(0)
        post = tensor_image(Path(row["post_path"]), normalization).unsqueeze(0)
        target_path = Path(row["target_path"]) if row.get("target_path") else (
            target_root / split / f"{row['event']}_{row['pair_id']}.png"
        )
        target = np.asarray(Image.open(target_path).convert("L"), dtype=np.uint8)
        with torch.inference_mode():
            prediction = model(pre, post).argmax(dim=1)[0].numpy().astype(np.uint8)
        valid = target != 255
        true = target[valid].astype(np.int64)
        pred = prediction[valid].astype(np.int64)
        matrix += np.bincount(true * 5 + pred, minlength=25).reshape(5, 5)
        pixel_count += int(valid.sum())
    per_class = {}
    ious = []
    for i, name in enumerate(LABELS):
        tp = int(matrix[i, i])
        fp = int(matrix[:, i].sum() - tp)
        fn = int(matrix[i, :].sum() - tp)
        union = tp + fp + fn
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        iou = tp / union if union else 0.0
        per_class[name] = {"precision": precision, "recall": recall, "iou": iou,
                           "support_pixels": int(matrix[i].sum())}
        if i > 0 and union:
            ious.append(iou)
    return {
        "split": split,
        "normalization": normalization,
        "fusion_mode": fusion_mode,
        "images": len(rows),
        "valid_pixels": pixel_count,
        "pixel_accuracy": float(matrix.trace() / matrix.sum()),
        "macro_iou_damage_classes": float(np.mean(ious)) if ious else 0.0,
        "class_names": LABELS,
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--normalization", choices=("imagenet", "unit"), required=True)
    parser.add_argument("--fusion-mode", choices=("pre_post_abs", "pre_post_signed", "abs_pre_post", "post_pre_abs", "pre_abs_post"), default="pre_post_abs")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--target-root", type=Path, default=TARGET_ROOT)
    args = parser.parse_args()
    result = evaluate(args.split, args.normalization, args.fusion_mode,
                      args.checkpoint, args.manifest, args.target_root)
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
