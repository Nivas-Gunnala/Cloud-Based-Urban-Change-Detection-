# Model compatibility audit

Date: 2026-11-23

## Finding

The web app is wired to `best_xbd_aid_5layer.pth`, a single-image, four-class
building-crop classifier. It predicts one label for the whole uploaded image:
`no-damage`, `minor-damage`, `major-damage`, or `destroyed`. It does not read
colored mask semantics or produce a per-pixel damage map. Feeding a colored
mask to it is outside its training input distribution, so the displayed class
is not a valid interpretation of red/yellow/green pixels.

## Saved model inventory relevant to the request

| Checkpoint | Structure | Task fit |
| --- | --- | --- |
| `best_xbd_aid_5layer.pth` | Full five-layer CNN; 4 output logits | Current app's single-crop classification. Not pixel segmentation. |
| `best_siamese_scratch.pth` | Paired-image classifier; 4 output logits | Building-level pre/post classification, not a pixel mask. |
| `best_siamese_unet.pth` | U-Net-style paired-image classifier; 4 output logits | Despite “U-Net” in the name, root notebook says classification, not pixel segmentation. |
| `xbd_reduced50/siamese_unet/best_xbd_siamese_unet.pth` | Encoder/fusion/decoder weights; final 1x1 head has 5 channels | Structurally consistent with five-class pixel segmentation and is the strongest candidate for a colored damage map. |

The corresponding `xbd_reduced50/siamese_unet/targets_192px_tr256_ev64/`
contains 384 grayscale target maps (256 train, 64 validation, 64 test); their
pixel IDs include 0, 1, 2, 3, 4, and 255. The scene manifest pairs pre-event
images, post-event images, and target-map paths. This supports the segmentation
interpretation of the nested five-channel checkpoint, but does not alone prove
the channel-to-color mapping or model quality.

## Blocker before using the segmentation checkpoint

The exact training/model source file for the nested five-channel checkpoint is
not present in the project folder. The available root Siamese U-Net notebook is
a different four-output classifier and cannot define or strictly load the
nested five-output checkpoint. The nested scene manifest also contains old
absolute target paths that do not exist at those recorded locations, although
the corresponding local target PNGs are present under the 192px target folder.
Consequently, preprocessing, output class-to-color mapping, validation metrics,
and strict architecture compatibility still need to be recovered or verified
before safely switching the web app.

## Recommended application behavior

For damage-mask visualization, the intended request should provide aligned
pre-disaster and post-disaster RGB images. A compatible segmentation model can
then produce a pixel map. The current upload form accepts only one image and
the current endpoint runs only the crop classifier. Do not interpret its
classification result as a red/yellow/green pixel decision.
