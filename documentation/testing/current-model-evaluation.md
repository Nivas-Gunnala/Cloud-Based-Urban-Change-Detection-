# Current damage model check

Date: 2026-11-23

## Setup

- Checkpoint: `best_xbd_aid_5layer.pth` (loaded strictly using the same
  architecture and preprocessing as the application).
- Split: test rows from
  `xbd_reduced50/cnn_damage_cnn/crop_manifest_96px_tr600_ev150.csv`.
- Resolved crop files under
  `xbd_reduced50/cnn_damage_cnn/crops_96px_tr600_ev150/test/<class>/`.
- 600 images were found: 150 per class. Inference ran on CPU with the API's
  RGB resize and ImageNet normalization.

## Confusion matrix

Rows are actual labels; columns are predicted labels.

| Actual \\ Predicted | No damage | Minor | Major | Destroyed |
| --- | ---: | ---: | ---: | ---: |
| No damage | 116 | 11 | 17 | 6 |
| Minor | 35 | 86 | 25 | 4 |
| Major | 23 | 32 | 76 | 19 |
| Destroyed | 16 | 12 | 4 | 118 |

Overall accuracy: **66.0%** (396/600).

For `destroyed`, precision is **80.3%** (118/147 predictions) and recall is
**78.7%** (118/150 actual destroyed crops). Among the 450 actual non-destroyed
crops, **29** were falsely predicted as destroyed (6.4%): 6 no-damage, 4 minor,
and 19 major. Thus there are false alarms, especially between major and
destroyed, but the evaluated sample does not show a broad tendency to label
most non-destroyed crops as destroyed.

The most frequent errors in this sample were minor damage predicted as no
damage (35/150), major damage predicted as minor (32/150), and major damage
predicted as destroyed (19/150). This indicates meaningful class confusion;
the model is not reliable enough for consequential damage assessment without
human review.

## Fine-tuned candidate comparison

With the user's approval, a separate candidate was fine-tuned from the current
checkpoint for 15 epochs maximum using only the manifest's 2,400 training crops,
train-time flips/rotations/color jitter, and validation macro-F1 early stopping.
The best validation checkpoint was epoch 8. The test split was not used to
select the epoch.

| Checkpoint | Test accuracy | Test macro-F1 | Destroyed precision | Destroyed recall |
| --- | ---: | ---: | ---: | ---: |
| Current app checkpoint | 66.0% | 65.7% | 80.3% | 78.7% |
| Fine-tuned candidate | 62.5% | 62.7% | 82.5% | 75.3% |

The candidate reduced false `destroyed` predictions among non-destroyed crops
from 29/450 (6.4%) to 24/450 (5.3%), but its overall accuracy, macro-F1,
major-damage recall, and destroyed recall were lower. It was therefore **not
promoted**. The app continues to use the original checkpoint. The candidate and
machine-readable comparison are preserved under
`training/artifacts/damage_cnn_candidate/` for review; neither overwrites the
original checkpoint.

## Interpretation and limitation

This verifies the current checkpoint on the project's held-out crop manifest;
it does not establish generalization to arbitrary uploads, different imagery,
mask/label images, or full pre/post disaster scenes. The user-provided example
preview appeared mask-like rather than like an RGB satellite crop, so it should
not be used to judge this model. Upload an actual post-disaster building crop
from the `images`/crop data, not a mask or label. No model was retrained or
changed for this check.
