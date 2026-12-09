# STAGE 31 protocol: standard baselines, image-level uncertainty, and a second structure (nuclei)

Written 2026-11-27, before any Stage 31 model was trained or evaluated and before the Lizard data were
obtained. Outputs go to results_v2/stage31/. Criteria, frozen thresholds and evaluation code are the
unchanged Stage 27/29 ones. No hyperparameter is tuned on held-out data.

## Reporting rule
Every arm and seed is run to completion and reported, whatever the outcome. An unfavourable result is
reported (at least briefly, with its numbers) and the corresponding claim is narrowed or withdrawn; it is
not omitted. The code and result files are released with the paper.

## B1. Classical structure-tensor baseline (no learning)
Orientation estimated directly from the H&E patch (half-scale held-out patches, same positions):
grey level = mean of RGB; gradients by Gaussian derivatives (sigma_d = 1 px); structure tensor J
smoothed with a Gaussian of integration scale sigma_i; (q1, q2) = s * g * (Jxx - Jyy, 2 Jxy) / (Jxx + Jyy + eps),
average-pooled 2x2 to the 64 x 64 evaluation grid as for the networks.
Free parameters, chosen on the DEVELOPMENT images only: sigma_i in {2, 4, 8, 16, 32} half-scale px,
sign s in {+1, -1} (gradients run across, not along, an elongated gland, so s = -1 is expected), and gain
g fitted by least squares of predicted on reference per-patch S on the development patches. Selection
criterion: development tensor-similarity Glass's Delta (Criterion C). Then evaluated once on held-out.
A second variant computes J on the full half-scale image (full-image context) with the same selected
parameters, reported alongside.

## B2. Standard deep baseline: ImageNet-pretrained ResNet-18
torchvision ResNet-18 (ImageNet weights), stem to layer3 (stride 16), ImageNet input normalization inside
the model; Q head = 1x1 conv to 2 channels, bilinear upsampling to 64 x 64; classification head = global
average pool + linear. Trained with the unchanged Stage 27 loop and hyperparameters (Adam 1e-3, batch 32,
<= 40 epochs, patience 6), half-scale input, exact D4 augmentation of training patches (as Stage 30 E1).
Seeds 42, 11, 22, 33, 55. Receptive field measured as for the other networks.

## B3. Image-level uncertainty
Cluster bootstrap over held-out images (2000 resamples, seed 0) of the three criteria (reimplemented
exactly: angular Glass's Delta and tensor Glass's Delta with the all-pairs re-pairing null, Pearson r),
for the seed-averaged value of each half-scale method (proposed C3, plain CNN C4, augmented A1/A2,
segmentation pipeline, ResNet-18 B2, structure tensor B1), and for the paired difference proposed minus
each other method. 95% percentile intervals.

## B4. Orientation features as a classifier (exploratory, extends Stage 30 E7)
Image-level features from E7 (predicted coherence, predicted mean S): logistic regression, leave-one-out
over the 80 held-out images, AUROC with a 2000-resample bootstrap CI; same with reference features.

## N. Second structure: nuclei (Lizard)
Purpose: a prospective test of the receptive-field rule derived from glands.
- Data: Lizard (colon H&E, 20x, nucleus instance masks; six sources). Source-held-out split fixed now:
  training/development = GlaS, CRAG and TCGA-derived images (development = 20% of these images,
  random, seed 42); held-out = DigestPath, CoNSeP and PanNuke-derived images. If the source naming
  of the files does not allow exactly this split, an addendum fixes the closest split before training.
- Reference: the unchanged per-instance covariance construction (>= 20 px, border < 2%, S >= 0.15).
  Native resolution, 128 px patches, stride 96, patch kept if >= 10% valid cells (if fewer than 300
  held-out patches result, an addendum lowers this to 5% before training).
- Networks (no classification head; loss = masked Q MSE only; otherwise the Stage 27 optimizer, batch,
  epochs and patience): compact equivariant (baseline network, RF 21 px) and equivariant networks with
  2 and 3 pools (RF 53 and about 108 px), native scale. Seeds 42, 11, 22, 33, 55 for the compact network,
  42, 11, 22 for the others.
- The median nucleus major-axis length is measured on the training images before training.
- PREDICTIONS (written before any nuclei model is trained):
  P1. Because nuclei are smaller than the compact network's receptive field, the compact equivariant
      network meets Criteria A-C in the majority of its seeds.
  P2. Enlarging the receptive field beyond the nucleus scale gives no large gain: the 3-pool network's
      mean tensor Glass's Delta exceeds the compact network's by less than 0.2.
  If P1 fails, the paper does not claim that the receptive-field rule generalizes. If P2 fails, the paper
  reports that additional context helped for nuclei too and limits the rule to a necessary condition.

### N addendum (2026-11-27, before any nuclei data were downloaded or inspected)
Lizard could not be obtained (the download page requires an institutional sign-in). PanNuke
(Gamper et al.; CC BY-NC-SA 4.0; 19 tissue types, 256 x 256 px patches at 40x with nucleus instance
masks, three official folds) is used instead, from the official TIA page. Changes to N:
- Split: the three official folds: fold 1 = training, fold 2 = development, fold 3 = held-out. All tissue
  types are used.
- Scale: patches are downsampled by 2 (area interpolation for images; every second pixel of the
  reference field, as for GlaS half scale) to about 20x, so each patch is 128 x 128 px, the network patch
  size; one patch per PanNuke image, kept if >= 10% of its cells are valid (5% if fewer than 300
  held-out patches result).
- Reference: instance map = union of the five nucleus-class channels; each instance is turned into
  (q1, q2) by the unchanged covariance construction at native (40x) resolution; minimum size 20 px at
  native resolution, border < 2%, S >= 0.15.
- Networks, seeds, loss and predictions P1 and P2 are unchanged; the median nucleus major-axis length is
  measured on fold 1 before training and reported in native and downsampled pixels.
