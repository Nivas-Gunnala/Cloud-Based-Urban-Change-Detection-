"""Train a new five-class Siamese U-Net segmentation candidate.

The existing checkpoints are read-only. Outputs go to
training/artifacts/siamese_segmentation_candidate/.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from segmentation.model import SiameseDamageUNet, load_segmentation_model


DATASET_ROOT = ROOT / "training/artifacts/full_segmentation_dataset"
MANIFEST = DATASET_ROOT / "manifest.csv"
TARGET_ROOT = DATASET_ROOT / "targets"
INITIAL_CHECKPOINT = ROOT / "xbd_reduced50/siamese_unet/best_xbd_siamese_unet.pth"
OUTPUT_DIR = ROOT / "training/artifacts/siamese_segmentation_full_candidate"
MEAN = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32)[:, None, None]
STD = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32)[:, None, None]
CLASS_NAMES = ("background", "no-damage", "minor-damage", "major-damage", "destroyed")


def tensor_image(path: Path) -> torch.Tensor:
    with Image.open(path) as source:
        image = source.convert("RGB").resize((192, 192), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32).copy() / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    return (tensor - MEAN) / STD


class ScenePairs(Dataset):
    def __init__(self, rows: list[dict[str, str]], augment: bool, target_root: Path):
        self.rows = rows
        self.augment = augment
        self.target_root = target_root

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        pre = tensor_image(Path(row["pre_path"]))
        post = tensor_image(Path(row["post_path"]))
        mask_path = self.target_root / row["split"] / f"{row['event']}_{row['pair_id']}.png"
        with Image.open(mask_path) as source:
            target = torch.from_numpy(np.asarray(source.convert("L"), dtype=np.uint8).copy().astype(np.int64))
        if self.augment:
            if random.random() < 0.5:
                pre, post, target = pre.flip(-1), post.flip(-1), target.flip(-1)
            if random.random() < 0.5:
                pre, post, target = pre.flip(-2), post.flip(-2), target.flip(-2)
            k = random.randrange(4)
            if k:
                pre = torch.rot90(pre, k, (-2, -1))
                post = torch.rot90(post, k, (-2, -1))
                target = torch.rot90(target, k, (-2, -1))
        return pre, post, target


def read_rows(manifest: Path) -> dict[str, list[dict[str, str]]]:
    result = {split: [] for split in ("train", "validation", "test")}
    with manifest.open("r", newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            split = row["split"].strip().lower()
            if split in result:
                row["split"] = split
                result[split].append(row)
    if any(not rows for rows in result.values()):
        raise ValueError("Train, validation, and test splits must all contain rows.")
    return result


def class_weights(rows: list[dict[str, str]], target_root: Path, device: torch.device) -> torch.Tensor:
    counts = np.zeros(5, dtype=np.int64)
    for row in rows:
        path = target_root / row["split"] / f"{row['event']}_{row['pair_id']}.png"
        array = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
        valid = array != 255
        counts += np.bincount(array[valid].astype(np.int64), minlength=5)
    weights = 1.0 / np.sqrt(np.maximum(counts, 1) / counts.sum())
    weights /= weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def metrics(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    matrix = np.zeros((5, 5), dtype=np.int64)
    with torch.inference_mode():
        for pre, post, target in loader:
            pred = model(pre.to(device), post.to(device)).argmax(1).cpu().numpy()
            truth = target.numpy()
            for actual, guess in zip(truth, pred):
                valid = actual != 255
                matrix += np.bincount(
                    (actual[valid].astype(np.int64) * 5 + guess[valid].astype(np.int64)),
                    minlength=25,
                ).reshape(5, 5)
    classes = {}
    damage_ious = []
    for i, name in enumerate(CLASS_NAMES):
        tp = int(matrix[i, i])
        union = int(matrix[i].sum() + matrix[:, i].sum() - tp)
        iou = tp / union if union else 0.0
        precision = tp / int(matrix[:, i].sum()) if matrix[:, i].sum() else 0.0
        recall = tp / int(matrix[i].sum()) if matrix[i].sum() else 0.0
        classes[name] = {"iou": iou, "precision": precision, "recall": recall,
                         "support_pixels": int(matrix[i].sum())}
        if i and union:
            damage_ious.append(iou)
    return {
        "pixel_accuracy": float(matrix.trace() / matrix.sum()),
        "macro_iou_damage_classes": float(np.mean(damage_ious)),
        "confusion_matrix": matrix.tolist(),
        "per_class": classes,
    }


def combined_loss(logits: torch.Tensor, target: torch.Tensor,
                  weights: torch.Tensor) -> torch.Tensor:
    ce = F.cross_entropy(logits, target, weight=weights, ignore_index=255)
    valid = (target != 255).unsqueeze(1)
    safe_target = target.masked_fill(target == 255, 0)
    one_hot = F.one_hot(safe_target, num_classes=5).permute(0, 3, 1, 2).float()
    probability = torch.softmax(logits, dim=1)
    probability = probability * valid
    one_hot = one_hot * valid
    intersection = (probability[:, 1:] * one_hot[:, 1:]).sum(dim=(0, 2, 3))
    denominator = probability[:, 1:].sum(dim=(0, 2, 3)) + one_hot[:, 1:].sum(dim=(0, 2, 3))
    dice = (2 * intersection + 1.0) / (denominator + 1.0)
    return ce + (1.0 - dice.mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--initial-checkpoint", type=Path, default=INITIAL_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--target-root", type=Path, default=TARGET_ROOT)
    parser.add_argument("--major-weight-multiplier", type=float, default=1.0)
    parser.add_argument("--initialize-from-existing", action="store_true",
                        help="Warm-start from the five-channel checkpoint; default is scratch.")
    args = parser.parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = read_rows(args.manifest)
    loaders = {
        split: DataLoader(ScenePairs(rows, split == "train", args.target_root), batch_size=args.batch_size,
                          shuffle=split == "train", num_workers=0,
                          pin_memory=device.type == "cuda")
        for split, rows in splits.items()
    }
    print("Device:", device, "| split sizes:", {k: len(v) for k, v in splits.items()}, flush=True)
    initial = load_segmentation_model(args.initial_checkpoint, device)
    print("Existing checkpoint validation:", json.dumps(metrics(initial, loaders["validation"], device)), flush=True)
    del initial
    model = SiameseDamageUNet()
    if args.initialize_from_existing:
        state = torch.load(args.initial_checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        print("Warm-started from the existing segmentation checkpoint.", flush=True)
    model.to(device)
    weights = class_weights(splits["train"], args.target_root, device)
    weights[3] *= args.major_weight_multiplier
    print("Class pixel weights (background, no-damage, minor, major, destroyed):",
          weights.cpu().tolist(), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "best_siamese_damage_segmentation_candidate.pth"
    best = -1.0
    stale = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        total, seen = 0.0, 0
        for pre, post, target in loaders["train"]:
            pre, post, target = pre.to(device), post.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = combined_loss(model(pre, post), target, weights)
            loss.backward()
            optimizer.step()
            total += loss.item() * pre.size(0)
            seen += pre.size(0)
        validation = metrics(model, loaders["validation"], device)
        scheduler.step(validation["macro_iou_damage_classes"])
        history.append({"epoch": epoch, "train_loss": total / seen,
                        "validation": validation,
                        "learning_rate": optimizer.param_groups[0]["lr"]})
        print(f"Epoch {epoch:02d}/{args.epochs}: loss={total/seen:.4f}, "
              f"val_pixel_acc={validation['pixel_accuracy']:.4f}, "
              f"val_damage_mIoU={validation['macro_iou_damage_classes']:.4f}, "
              f"elapsed={time.time()-start:.1f}s", flush=True)
        if validation["macro_iou_damage_classes"] > best:
            best = validation["macro_iou_damage_classes"]
            stale = 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Early stopping after {epoch} epochs.", flush=True)
                break
    (args.output_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    candidate = load_segmentation_model(checkpoint, device)
    result = {
        "checkpoint": str(checkpoint),
        "training_rows": len(splits["train"]),
        "validation_rows": len(splits["validation"]),
        "test_rows": len(splits["test"]),
        "best_validation": metrics(candidate, loaders["validation"], device),
        "test": metrics(candidate, loaders["test"], device),
    }
    (args.output_dir / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Saved candidate comparison:", args.output_dir / "evaluation.json", flush=True)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
