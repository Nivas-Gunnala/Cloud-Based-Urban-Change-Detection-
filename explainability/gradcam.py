"""Grad-CAM inference and evaluation for the existing xBD DamageCNN."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

try:
    from .utils import CLASS_NAMES, DamageCNN, class_name, get_device, load_model, prepare_image
    from .visualization import make_heatmap, make_overlay
except ImportError:  # Allows running as `python explainability/gradcam.py`.
    from utils import CLASS_NAMES, DamageCNN, class_name, get_device, load_model, prepare_image
    from visualization import make_heatmap, make_overlay


@dataclass
class Explanation:
    predicted_index: int
    predicted_class: str
    confidence: float
    heatmap: Image.Image
    overlay: Image.Image
    cam: np.ndarray


class GradCAM:
    """Grad-CAM for the final convolutional block (before its final pooling)."""

    def __init__(self, model: DamageCNN, target_layer: torch.nn.Module | None = None) -> None:
        self.model = model
        # Final convolutional activation (after ReLU, before the last pool).
        self.target_layer = target_layer or model.features[18]
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles = [
            self.target_layer.register_forward_hook(self._save_activation),
            self.target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module: torch.nn.Module, _inputs: Any, output: torch.Tensor) -> None:
        self.activations = output

    def _save_gradient(self, _module: torch.nn.Module, _grad_input: Any, grad_output: Any) -> None:
        self.gradients = grad_output[0]

    def explain(self, original: Image.Image, input_tensor: torch.Tensor,
                target_index: int | None = None) -> Explanation:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)
        predicted_index = int(probabilities.argmax(dim=1).item())
        index = predicted_index if target_index is None else target_index
        if index < 0 or index >= len(CLASS_NAMES):
            raise ValueError(f"target_index must be between 0 and {len(CLASS_NAMES)-1}.")
        logits[0, index].backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM did not capture activations and gradients.")
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=(160, 160), mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        peak = float(cam.max())
        if not np.isfinite(cam).all() or peak <= 1e-12:
            raise RuntimeError("Grad-CAM is blank or non-finite for this prediction.")
        cam = np.clip(cam / peak, 0.0, 1.0)
        heatmap = make_heatmap(original, cam)
        return Explanation(
            predicted_index=predicted_index,
            predicted_class=class_name(predicted_index),
            confidence=float(probabilities[0, predicted_index].item()),
            heatmap=heatmap,
            overlay=make_overlay(original, heatmap),
            cam=cam,
        )

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def explain_image(model: DamageCNN, image: Image.Image, device: torch.device,
                  target_index: int | None = None) -> Explanation:
    engine = GradCAM(model)
    try:
        return engine.explain(image, prepare_image(image, device), target_index)
    finally:
        engine.close()


def run_test_manifest(manifest: Path, crop_root: Path, checkpoint: Path, output_dir: Path,
                      samples_per_class: int = 3, device_name: str = "auto") -> Path:
    """Explain a deterministic, class-balanced sample from a held-out CSV manifest."""
    if samples_per_class < 1:
        raise ValueError("samples_per_class must be at least 1.")
    device = get_device(device_name)
    model = load_model(checkpoint, device)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str | float | bool]] = []
    with manifest.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"crop_path", "split", "label", "label_idx"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest must contain columns: {', '.join(sorted(required))}")
        test_rows = [r for r in reader if r["split"].strip().lower() == "test"]

    selected: list[dict[str, str]] = []
    for label in CLASS_NAMES:
        class_rows = sorted((r for r in test_rows if r["label"] == label), key=lambda r: r["crop_path"])
        existing: list[tuple[dict[str, str], Path]] = []
        for row in class_rows:
            path = Path(row["crop_path"])
            if not path.is_file():
                path = crop_root / "test" / label / Path(row["crop_path"]).name
            if path.is_file():
                existing.append((row, path))
        if len(existing) < samples_per_class:
            raise FileNotFoundError(
                f"Only {len(existing)} test crops exist for {label}; need {samples_per_class}. "
                f"Check crop root {crop_root}."
            )
        selected.extend({**row, "_resolved_crop": str(path)} for row, path in existing[:samples_per_class])

    engine = GradCAM(model)
    try:
        for ordinal, row in enumerate(selected, start=1):
            actual = row["label"]
            crop_path = Path(row["_resolved_crop"])
            with Image.open(crop_path) as opened:
                original = opened.convert("RGB")
            result = engine.explain(original, prepare_image(original, device))
            safe_stem = f"{ordinal:02d}_{actual}_{crop_path.stem}"
            original_path = output_dir / f"{safe_stem}_original.png"
            heatmap_path = output_dir / f"{safe_stem}_heatmap.png"
            overlay_path = output_dir / f"{safe_stem}_overlay.png"
            original.save(original_path)
            result.heatmap.save(heatmap_path)
            result.overlay.save(overlay_path)
            rows.append({
                "image_filename": crop_path.name,
                "actual_label": actual,
                "predicted_label": result.predicted_class,
                "confidence": f"{result.confidence:.6f}",
                "correct": result.predicted_class == actual,
                "original_image_path": str(original_path.relative_to(output_dir)),
                "heatmap_path": str(heatmap_path.relative_to(output_dir)),
                "overlay_path": str(overlay_path.relative_to(output_dir)),
                "cam_min": f"{float(result.cam.min()):.6f}",
                "cam_max": f"{float(result.cam.max()):.6f}",
                "cam_std": f"{float(result.cam.std()):.6f}",
            })
    finally:
        engine.close()

    report_path = output_dir / "gradcam_results.csv"
    with report_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return report_path


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Single image to explain.")
    parser.add_argument("--manifest", type=Path, default=project_root / "xbd_reduced50/cnn_damage_cnn/crop_manifest_96px_tr600_ev150.csv")
    parser.add_argument("--crop-root", type=Path, default=project_root / "xbd_reduced50/cnn_damage_cnn/crops_96px_tr600_ev150")
    parser.add_argument("--checkpoint", type=Path, default=project_root / "best_xbd_aid_5layer.pth")
    parser.add_argument("--output-dir", type=Path, default=project_root / "explainability/outputs")
    parser.add_argument("--samples-per-class", type=int, default=3)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    args = parser.parse_args()

    if args.image:
        device = get_device(args.device)
        model = load_model(args.checkpoint, device)
        with Image.open(args.image) as opened:
            original = opened.convert("RGB")
        result = explain_image(model, original, device)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        stem = args.image.stem
        original.save(args.output_dir / f"{stem}_original.png")
        result.heatmap.save(args.output_dir / f"{stem}_heatmap.png")
        result.overlay.save(args.output_dir / f"{stem}_overlay.png")
        print(f"{result.predicted_class}: {result.confidence:.4f}")
    else:
        report = run_test_manifest(args.manifest, args.crop_root, args.checkpoint,
                                   args.output_dir, args.samples_per_class, args.device)
        print(f"Saved results: {report}")


if __name__ == "__main__":
    main()
