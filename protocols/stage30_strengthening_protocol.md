# STAGE 30 protocol: strengthening experiments for the context-matched model

Written 2026-11-26, before any Stage 30 model was trained or evaluated. All Stage 30 outputs go to
results_v2/stage30/. Training loop, hyperparameters, criteria, frozen thresholds and evaluation code are
the unchanged Stage 27/29 ones (stage27_train_and_evaluate.py); only the model constructor, the patch
cache and (for E1) a training-time augmentation are substituted. No hyperparameter is tuned on held-out
data. Every arm and seed is reported, whatever the outcome.

Decision rule for "meets the anatomical criteria" (unchanged from Stage 29): pooled held-out Criteria A,
B and C all met (Glass's Delta >= 0.5, r >= 0.30, Glass's Delta >= 0.5) in the majority of seeds.

## E1. Non-equivariant network with rotation/flip augmentation
Question: can a plain CNN given the same context and trained with symmetry augmentation match the
equivariant model?
- A1: CNNLRF (width 32, 80,098 params), half scale, with D4 augmentation.
- A2: CNNLRF width 21 (about 35k params, parameter-matched to Model3LRF's 34,234), half scale, D4 augmentation.
- Augmentation: for every training patch independently, a random rotation by k*90 degrees (k uniform in
  0..3) and a random horizontal flip (p = 0.5), applied to image, (q1, q2) and valid mask. Exact
  transformation of the rank-2 target: rotation by 90 degrees maps (q1, q2) -> (-q1, -q2); a flip maps
  (q1, q2) -> (q1, -q2). These are exact (no interpolation). Augmentation RNG seeded from the run seed.
  Development and held-out data are not augmented.
- Seeds 42, 11, 22, 33, 55.

## E2. Centred-grid rotation test for the context-matched model
Question: does the centred-grid protocol restore exact 90-degree equivariance in the proposed model too?
- Find, on random inputs and before any held-out evaluation, the input sizes in [113, 128] for which the
  frozen C3 (seed 42) checkpoint is exactly 90-degree equivariant at the centre output pixel
  (relative error < 1e-3). Use the size closest to 128.
- Run the Stage 12 Criterion D procedure (same angles, same frozen thresholds, held-out half-scale
  patches centre-cropped to that size) on all C3 checkpoints. Report next to the 128 px result.
  Thresholds were calibrated at native scale, so pass counts are descriptive; the primary quantity is the
  90-degree error.

### E2 addendum (after the random-input size search, before any held-out E2 evaluation)
The search found no size in [113, 128] with an exact centre-pixel result: Model3LRF upsamples its Q field
to H//2, which is even whenever the internal grids are centred (sizes 113 and 121), so the output grid
has no single centre pixel. The readout is therefore changed to the value at the geometric centre of the
output grid (mean of the central 2 x 2 cells for an even grid; the centre pixel for an odd grid). On
random inputs this gives a 90-degree error of about 1e-5 at 113 and 121 px (full-field relative error
3e-6) and 0.66-1.31 at all other sizes. Chosen size: 121 px. The held-out evaluation reports, for every
C3 seed: 128 px with the original centre-pixel readout, 128 px with the geometric-centre readout, and
121 px with the geometric-centre readout.

## E3. Five seeds
Add seeds 33 and 55 to Stage 29 arms C1, C2, C3 and C4 (same code, same caches; written next to the
existing seeds in results_v2/stage29_context/<arm>/seed_33 and seed_55). Model 3 already has
five seeds (Stage 27). Report 5-seed mean +/- SD; the 3-seed numbers remain in the result files.

## E4. Patient-disjoint partition
Build a half-scale cache of the Stage 27 patient-disjoint partition (same image lists, same inner/dev
rule, scale-0.5 construction identical to Stage 29). Train C3 (Model3LRF, half scale) with seeds 42, 11,
22, 33, 55 and evaluate on the patient-disjoint held-out group (one pooled split). Compare with the Stage
27 patient-disjoint Model 3 result.

## E5. Receptive-field sweep
Question: does anatomical agreement increase as the receptive field approaches gland size?
- Generalized Model3LRF with n_pools in {1, 2, 3, 4} stride-2 antialiased pools (n_pools + 1 equivariant
  blocks, same width 8 regular fields, typed Q head, upsampled to H/2), half scale.
  n_pools = 3 is identical to C3 (reused, not retrained; identity checked by parameter count and
  architecture).
- Seeds 42, 11, 22. Receptive field measured with receptive_field_px (random input), reported in input
  pixels and in native pixels (x2).
- Reported as a curve; no new decision rule.

## E6. Segmentation-based baseline
Question: does an explicit "segment, then measure" pipeline do as well?
- U-Net-style network (4 levels, plain convolutions) trained to predict a binary gland mask (from the
  GlaS instance annotation) on the same half-scale train_inner images, development early stopping on the
  same dev images, same optimizer settings (Adam 1e-3, batch 32 random 128 px crops, at most 40 epochs,
  patience 6), seeds 42, 11, 22.
- Inference on full held-out half-scale images; threshold 0.5; the predicted mask is upsampled to native
  resolution (nearest neighbour), split into connected components, and each component is turned into
  (q1, q2) with exactly the native-resolution reference code (covariance, S, >= 20 px, border < 2%,
  S >= 0.15); the resulting field is subsampled [::2, ::2] exactly like the reference field of the
  half-scale cache.
- Evaluated with Criteria A-C on exactly the held-out half-scale patches (same positions), per-patch
  means over the reference-valid cells, as for the networks.
- Note: this baseline uses full-image context at inference, which favours it relative to the patch-based
  networks; reported as such.

## E7. Pathology association of learned orientation (exploratory)
Image-level features from the proposed model's full-image prediction on the 80 held-out GlaS images,
averaged over the C3 seeds: (i) mean predicted S over tissue predicted as gland (reference-valid cells),
(ii) global nematic coherence |mean Q| / mean S over the same cells. Same features from the reference.
Benign versus malignant: Mann-Whitney U, Holm correction over the feature set, and AUROC. Exploratory;
labelled as such.

## Reporting
All arms and seeds reported. Results that do not favour the proposed model are reported in the main
text or in a supplementary table referenced from the main text.
