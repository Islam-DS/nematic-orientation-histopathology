# STAGE 32 protocol: response to an independent second review of manuscript v5

Written 2026-12-03, before any Stage 32 model was trained or any Stage 32 analysis was run. Outputs go to
results_v2/stage32/. Frozen criteria, thresholds and evaluation code are the unchanged Stage 27/29 ones.
No hyperparameter is tuned on held-out data. Reporting rule as in Stage 31: every arm, seed and analysis
listed here is run and reported, whatever the outcome; unfavourable results narrow the claims, they are not
omitted.

## Checks already done before writing this protocol
- PanNuke (300-image pre-check; superseded by the full check in results_v2/stage31/N_pannuke/collision_check.json, which found 496 raw ids shared between channels in 159 of 7,901 images, resolved by the offset): in 300 fold-1 images no raw instance id occurs in more than one of the five class channels, and
  97 of 3,519,192 foreground pixels (0.003%) are labelled in two channels (later channel wins). The
  conversion adds a channel-specific offset ((c+1)*100000) so ids are unique by construction.
- Receptive field convention: gradient of the centre output cell w.r.t. a random input, extent of input
  pixels with |grad| > 1e-6 * max (stage29_context_models.receptive_field_px); proposed model 109 px at
  128 px input as well as at 256 px (108 in the text was a rounding of an earlier measurement; corrected
  to 109 throughout).

## E1. Receptive field at fixed depth and parameter count (dilation)
Model: stage32_models.DilatedCompact(d1=2, d2=8, d3=8): the compact baseline layout (two 5x5 equivariant
blocks, one antialiased stride-2 pool, 3x3 typed Q head; 11,674 parameters, identical to the baseline) with
dilated convolutions whose angular basis is identical to the undilated one (verified: parameter count
11,674 for every dilation). Measured receptive field 109 px, equal to the proposed model. Half-scale
GlaS cache, Stage 27 loop and hyperparameters, seeds 42, 11, 22.
Prediction E1: the dilated compact network meets Criteria A-C in at least 2 of 3 seeds.
- If E1 holds: receptive field, not depth or parameter count, is sufficient to explain the gain.
- If E1 fails: the paper states that receptive field is necessary but that depth/hierarchical
  features (or the sparse sampling of dilated filters) also contribute, and the causal claim is narrowed.

## E2. Receptive field in tissue units at fixed architecture (input scale)
The unchanged compact baseline network (11,674 parameters, receptive field 21 input px) on quarter-scale
input (cache built with stage29_build_scaled_cache --scale 0.25; receptive field 84 native px), seeds 42,
11, 22. Together with the existing native (21 native px) and half-scale (42 native px) runs this gives a
fixed-architecture series. Descriptive: reported as is; no threshold prediction.

## E3. Q-only model for the pathology association
Proposed model (Model3LRF, half scale) trained with the Q loss only (classification term not optimized),
seeds 42, 11, 22, 33, 55; criteria A-C reported. The Stage 30 E7 image-level pathology analysis is repeated
unchanged with these checkpoints (predicted coherence and mean S, benign vs malignant, Mann-Whitney, Holm,
AUROC), plus a bootstrap 95% CI (2000 image resamples) for the AUROC of both the multitask and Q-only
coherence. Interpretation fixed now: if the coherence difference (Holm p < 0.05) persists in the Q-only
model, the association is not produced by the classification task; if it does not, the paper states that
it depended on the shared classification training.

## Analyses without training (on existing checkpoints/predictions)
- A1 low-magnitude predictions: angular Glass's Delta restricted to patches whose mean predicted S is at
  least tau, tau in {0, 0.05, 0.10}, with the fraction of patches retained; baseline M3 and proposed C3.
- A2 gland size: 25/50/75/90th percentiles of valid gland major-axis extent and the fraction of glands
  longer than the receptive field of each network (native px).
- A3 anisotropy threshold: (i) number and fraction of glands excluded, by reason and by benign/malignant
  image; (ii) C3 criteria A-C on held-out patches when the evaluation is restricted to reference cells with
  S >= 0.25 and S >= 0.35 (in addition to the frozen 0.15).
- A4 patient-disjoint split composition: patients and images per split, benign/malignant counts.
- A5 image-level 95% CIs for the proposed model (from the Stage 31 cluster bootstrap) reported in the text.
- A6 cost: parameters, multiply-accumulate operations for one 128 px patch, GPU inference time per patch
  (batch 64, mean of 50 runs after warm-up) and peak GPU memory, for M3, C3, A1, A2, B2 and the U-Net.
- A7 exact lattice rotations: rotation error of C3 at 90, 180 and 270 degrees (and the two axis flips),
  128 px and centred 121 px inputs, geometric-centre readout; reported separately from the interpolated
  angles of Criterion D, which are described as approximate rotation robustness.

## Text changes (no new data)
Related work on subsampling and equivariance (including Romero et al. 2020 on stride and even-sized inputs)
and the parity result reframed as a practical test protocol; Criterion D split into exact lattice rotations
and interpolated robustness; receptive-field measurement, Glass's Delta null and PanNuke conversion
described in Methods; generalization to other structures stated as a hypothesis; limitations expanded
(no expert orientation review, no external institution, no pretrained equivariant model).
