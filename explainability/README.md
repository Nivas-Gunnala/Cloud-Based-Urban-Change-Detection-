# Phase 3: Grad-CAM explainability

This module explains predictions from the existing five-layer `DamageCNN` in
`xBD_AID_5Layer_CNN_FAST.ipynb`. It loads `best_xbd_aid_5layer.pth` as a strict
state dictionary. It does not retrain or edit that checkpoint.

## Verified model details

- Architecture: five convolution blocks (32, 64, 128, 192, 256 channels),
  adaptive average pooling, then a 512/256/128 fully connected classifier.
- Checkpoint: repository-root `best_xbd_aid_5layer.pth`; its parameter names
  and tensor shapes match the notebook model.
- Classes, in output index order: `no-damage`, `minor-damage`, `major-damage`,
  `destroyed`.
- Evaluation preprocessing: RGB, resize to 160 x 160 with bilinear
  interpolation, convert to `[0, 1]` float tensor, then ImageNet mean/std
  normalization (`[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`).
- Grad-CAM target: final convolution block's ReLU output, before the final
  max-pool layer. The resulting map is coarse (about 10 x 10 before upscaling).
- Device: CUDA is selected automatically when available; otherwise CPU is used.

## Run one image

From the project root:

```powershell
python -m explainability.gradcam --image "path/to/building-crop.png"
```

Outputs are written under `explainability/outputs/` by default. To choose a
different checkpoint, output folder, or device, pass `--checkpoint`,
`--output-dir`, and `--device cpu|cuda|auto`.

## Evaluate held-out crops

```powershell
python -m explainability.gradcam --samples-per-class 3
```

This takes a deterministic sample from every class in the test split referenced
by `xbd_reduced50/cnn_damage_cnn/crop_manifest_96px_tr600_ev150.csv`. The
manifest's recorded crop paths refer to an older absolute location, so the
runner resolves each filename under the local
`xbd_reduced50/cnn_damage_cnn/crops_96px_tr600_ev150/test/<class>/` directory.
Set `--manifest`, `--crop-root`, and `--samples-per-class` to use another
manifest or sample count. Each sample produces an original crop, heatmap, and
overlay. `gradcam_results.csv` records actual/predicted labels, confidence,
correctness, output names, and basic heatmap statistics.

## Results from the initial run

The initial CPU run processed 12 held-out crops, three per class, and wrote all
36 requested images plus `gradcam_results.csv`. All CAM arrays were finite and
non-constant (standard deviations ranged from 0.158 to 0.295); this is a basic
blank-map check, not proof that every explanation is useful. Five of the 12
sampled predictions matched their labels. This small, deterministic sample is
not a performance estimate; the saved CSV shows each result individually.

The test crops are variable-sized building crops and are resized to the
training notebook's 160 x 160 input size. The saved files are small source crops,
so the final-layer CAM has limited spatial detail. Grad-CAM highlights regions
associated with a chosen class score; it does not prove that a prediction is
correct, causal, or reliable. Heatmaps should be interpreted alongside the
original image and model evaluation metrics.

## Dependencies and limitations

The environment needs PyTorch, Pillow, NumPy, and OpenCV (`cv2`). This
implementation does not depend on torchvision because the installed
torch/torchvision pair in the inspected environment fails during torchvision
import (`torchvision::nms` operator missing). Preprocessing is implemented with
Pillow and PyTorch to match the notebook's deterministic evaluation transform.
The current environment has no available CUDA device, so inference ran on CPU.
