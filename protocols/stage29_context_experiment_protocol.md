# Stage 29: Spatial-context diagnostic experiment (protocol, written before any run)

Date: 2026-11-26. Status: specified before any Stage 29 model was trained or evaluated.

## Question
Stage 28's root-cause matrix identified insufficient spatial context as the most directly quantified
candidate explanation for the negative result, but did not test it:

- Model 3's theoretical receptive field is about 20 px (two 5x5 convolutions, one stride-2 pool, a 3x3 head).
- The median valid gland has an estimated major-axis extent of about 180 px; 79% exceed the 128 px patch.

Stage 29 tests whether giving the typed D8-equivariant network enough spatial context to see whole
glands produces the anatomical correspondence that Model 3 did not.

## Fixed (unchanged from Stages 10-28)
- Anatomical reference (Stage 4 fields), validity rules, canonical GlaS split (train_inner/dev/testA/testB image lists).
- Typed Q head: D8.irrep(1,2) output, loss L_class + 1.0 * L_Q, Adam lr 1e-3, batch 32, max 40 epochs, patience 6.
- Evaluation code (Stage 11 Criteria A-C, Stage 12 Criterion D), and the frozen thresholds (never recalibrated).
- Model outputs are evaluated at H/2 x W/2 of the input patch, exactly as Model 3.

## Factors varied
1. Receptive field: Model 3 (about 20 px) vs Model 3-LRF (four equivariant blocks, three stride-2 pools,
   theoretical receptive field about 120 px, i.e. close to the whole 128 px patch; Q field bilinearly
   upsampled to H/2 so the evaluation is identical).
2. Input scale: native (1.0) vs half (0.5). At 0.5, images and Stage 4 fields are downsampled
   (images: area interpolation; fields: every second pixel, which preserves per-gland constant values),
   and patches of 128 px therefore cover 256 native px, enough to contain the median gland.
   Patch stride is scaled with the image (48 px at 0.5), keeping the same overlap in native units.
   The 10% valid-pixel retention rule is unchanged.

## Arms (3 seeds each: 42, 11, 22)
- C1: Model 3 at scale 0.5 (more context per patch, small receptive field)
- C2: Model 3-LRF at scale 1.0 (large receptive field, original patch context)
- C3: Model 3-LRF at scale 0.5 (large receptive field and whole-gland context)
- C4: non-equivariant CNN-LRF at scale 0.5 (same layout as C3, plain convolutions, plain 2-channel Q output)

## Decision rule (fixed now)
- Primary: an arm "meets the anatomical criteria" if the pooled held-out Criteria A, B and C are all met
  (Glass's Delta >= 0.5, r >= 0.30, Glass's Delta >= 0.5) in at least 2 of 3 seeds.
- Context hypothesis supported: C3 meets the anatomical criteria.
- Context hypothesis not supported: C3 does not meet them, and its pooled A-C effect sizes stay close to Model 3's.
- Intermediate outcomes (clear improvement without meeting thresholds) are reported as such, without
  re-labelling them as success.
- Criterion D is reported for all arms. For scale-0.5 arms it is descriptive only, since its thresholds
  were calibrated at native scale.
- C4 versus C3 is descriptive: it indicates whether any context effect depends on equivariance.

## Addendum (same day, before any Stage 29 training or held-out evaluation)
While checking the new architectures, a grid-parity effect was found: with stride-2 pooling, a D8
network is exactly equivariant to 90-degree rotation only when the input size keeps the subsampling grid
centred (odd sizes such as 127 or 129). On the 128 px patches used throughout Stages 10-28, the trained
Model 3 checkpoint has a relative 90-degree error of about 1.2 on random inputs, versus 0.0 at 127 and
129 px. Criterion D was measured on 128 px patches.

Added arm P (no training): re-run the Stage 12 Criterion D procedure (same angles, same frozen
thresholds, same held-out patches) on the frozen Model 3 checkpoint with every held-out patch
centre-cropped to 127 px. Reported alongside the original 128 px result. Criteria A-C do not involve
rotation and are not re-run for arm P. This does not change the frozen primary result; it tests whether
the rotation-consistency shortfall is partly an input-size artifact.

Addendum 2 (after the 127 px run of arm P, before any Stage 29 training arm finished): the 127 px crop
makes the input grid odd, but the Q output grid is then 64 x 64, whose "centre pixel" is half a cell from
the rotation centre, so the centre-pixel test is still not at the true centre (127 px result: 2 of 9
angles; 128 px: 4 of 9; both reported). A 125 px crop gives a 63 x 63 output whose centre pixel is the
rotation centre (random-input centre-pixel 90-degree error: 0.0 at 125 px, 0.88 at 127, 1.47 at 128).
Arm P is therefore also run at 125 px; all three sizes are reported.

Addendum 3 (added after the C3 GlaS results were seen): external evaluation of the three frozen C3
checkpoints on CRAG with the unchanged Stage 17 image-level procedure (and the Stage 11 patch-level
metric), using CRAG images and the frozen Stage 17 CRAG reference fields downsampled exactly as in the
scale-0.5 GlaS cache. No retraining, no threshold change. Labelled post hoc in the manuscript.

## Reporting
All arms and seeds are reported, whatever the outcome. No hyperparameter is tuned on held-out data.
This is a post hoc diagnostic added after the primary result; it does not replace or modify the
primary Stage 10-28 results, and it is labelled as such in the manuscript.
