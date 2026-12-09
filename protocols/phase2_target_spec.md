# Phase 2 anatomical target — design specification

Status: design/diagnostic document only. **No model has been trained.**
This defines the **annotation-derived anatomical orientation target** (not
a "ground truth tissue orientation field" — see closing caveat). All
numbers below come from running `code_v2/anatomy_targets.py` and
`code_v2/generate_anatomy_diagnostics.py` against the full GlaS dataset
(165 images, 1530 gland instances), reused via `code/data_prep.py`
without modification.

See `docs_v2/phase2_target_math.md` for the mathematical definitions and
the rotation-equivariance proof this spec implements.

## 1. Gland-level computation: full image, before patching (Addendum 1)

`analyze_glands()` and `build_full_image_field()` operate on the
**unpatched, full-resolution** GlaS image and its labeled mask. The dense
`(q1, q2, S, phi, valid)` field is only cropped into 128x128/stride-96
patches (via `crop_field_to_patches`, verified in
`tests_v2/test_anatomy_targets.py` #7 to match `code/data_prep.py`'s patch
grid exactly) as the LAST step. **(H) Every gland's PCA is therefore
computed once, from its complete mask, regardless of how many patches it
later falls into** — there is no separate per-patch PCA computation
anywhere in this pipeline, so the "how many patch-crops does this affect"
question in the addendum does not apply to this design (it would only
apply to a per-patch-PCA design, which was not built).

## 2. Border-truncated glands (Addendum 2) — (I)

Full-dataset measurement: **995 / 1530 instances (65.0%) touch the image
border at all** (>=1 pixel on row 0, row H-1, col 0, or col W-1). A binary
"touches at all" exclusion rule was **rejected** — it would discard nearly
two-thirds of the dataset, and closer inspection shows most touching
instances graze the border lightly (median border-pixel-fraction of the
gland's own mask = 1.2%) rather than being substantially cut off.

**Chosen rule:** a gland is `border_truncated` if the fraction of its own
pixels lying exactly on the image border is `>= 0.02` (2%). This is a
graduated, magnitude-aware proxy for "how much of the object is likely
missing," consistent with the concern (PCA/eigenvalue estimates on a
partially-observed shape are biased) scaling with the *severity* of
truncation, not merely its presence.

- **343 / 1530 instances (22.4%) are excluded under this rule.**
- This is reported as a distinct flag (`border_truncated`) from the
  near-isotropic exclusion, not merged with it, so Phase 2 can later
  reconsider the threshold independently if 22.4% proves too aggressive
  (or not aggressive enough) once training-time results give more
  information — that reconsideration would itself need a fresh
  pre-registration, per the discipline established in Phase 1/1R.

## 3. Near-isotropic exclusion rule

`S_cov` (covariance-eigenvalue anisotropy) across all 1522 valid-sized
glands: mean 0.51, median 0.51, p10 = 0.187, p25 = 0.314. Choosing
`S_threshold = 0.15` sits just below the 10th percentile — **101 / 1522
glands (6.6%) are excluded** as near-isotropic. This is deliberately a
modest, conservative cut (most of the distribution's mass is well above
it); it only removes genuinely close-to-circular glands where a director
angle is close to meaningless, rather than aggressively pruning the
moderate-anisotropy middle of the distribution. Plot:
`results_v2/anatomy_targets/S_cov_distribution.png`.

## 4. Two independent anisotropy/angle measures (Addendum 3) — (J)

`S_cov` (pixel-mass covariance eigenvalues) vs `S_contour` (OpenCV
`fitEllipse` on the boundary contour — a genuinely different information
source, per Addendum 3, not a reparametrization of the same eigenvalues).

Measured over 1522 comparable instances:

- **Angle agreement is excellent**: mean |phi_cov - phi_contour| = 1.40
  deg, median = 0.50 deg, 98.5% agree within 10 deg. Orientation itself is
  a robust, measure-independent quantity.
- **Magnitude agreement is more nuanced**: Pearson r = 0.971 (very high
  *rank* correlation) but mean absolute difference = 0.203, with a
  **systematic, signed bias**: `S_contour` is on average 0.20 *lower* than
  `S_cov` (mean signed difference = -0.202, median = -0.218). Scatter plot
  and histogram: `results_v2/anatomy_targets/S_measure_agreement.png`.
- **Plausible explanation** (not independently confirmed, flagged as
  such): many GlaS glands are annular/tubular with a lumen (visible in the
  diagnostic panels). The pixel MASS is concentrated in the epithelial
  wall, away from the shape's centroid, which *inflates* the covariance-
  based eigenvalue spread relative to a solid ellipse of the same outer
  boundary — while `fitEllipse` only sees the outer envelope and is
  insensitive to this internal mass redistribution. This would predict
  exactly the observed direction of the bias (S_cov systematically higher)
  for hollow/annular shapes, consistent with what GlaS gland morphology
  looks like in the diagnostic panels, but this mechanism was not tested
  in isolation.

**Selected definition: `S_cov`** (pixel-covariance), used as both the
gating threshold and the target magnitude. Rationale: (a) it is derived
directly from the same eigendecomposition that yields `phi_cov`, keeping
angle and magnitude internally consistent from one computation rather than
mixing two different geometric constructions; (b) `S_contour` requires a
successful contour extraction and 5-point ellipse fit, which can fail for
degenerate/tiny/fragmented shapes (see next section), making it a less
robust default; (c) the excellent angle agreement means the choice of
magnitude measure does not affect *where* the anisotropy axis points, only
how confidently large patches of the target field are weighted — a
secondary concern that can be revisited. `S_contour` is retained in the
codebase and diagnostic outputs as an explicit alternative/sanity check,
not deleted.

## 5. Patch-level aggregation rule

**GlaS instance masks are single-label per pixel by construction** (each
pixel is background or exactly one gland id) — verified directly (no
pixel has two labels in a single-channel labeled BMP). So "overlapping
gland masks" in the literal sense specified does not arise in this
dataset; the real design question is how to handle **background** pixels
and gland **boundaries**.

**Alternatives considered:**
- *Distance-weighted accumulation from gland centers/boundaries* — rejected.
  This would assign a (fabricated) orientation to stroma/background pixels
  based on proximity to nearby glands, contradicting the explicit
  instruction to "exclude pixels where orientation is not identifiable,
  rather than inventing an angle." It would also smear two glands'
  orientations together in the gap between them, where no annotation
  evidence supports any particular blended value.
- *Nearest-gland assignment with confidence* — rejected for the same
  reason (background pixels would still receive a definite, non-zero
  target derived from a gland they are not actually part of).
- *Localized kernel aggregation* (e.g. Gaussian-smoothing the discrete
  per-pixel field) — considered for softening hard gland-boundary edges,
  but rejected as an unnecessary added hyperparameter (kernel width) with
  no anatomical justification, when the underlying annotation is already
  a hard instance label.

**Chosen rule: exact per-pixel label assignment, no extrapolation.** Every
pixel takes the `(q1, q2)` of the gland instance it is labeled as
belonging to, IF that gland passes size/border/anisotropy validity; every
other pixel (background, or belonging to an excluded gland) is `(0, 0)`
with an explicit `valid=False` flag. This is the simplest rule consistent
with "exclude rather than invent," and because the field is built
per-pixel (not per-patch), **patches with multiple differently-oriented
glands naturally show spatially varying targets** — no patch is ever
assigned one broadcast angle. Edge cases fall out directly:
- *Patch with no glands*: `valid` is all-False; contributes nothing to a
  masked training loss.
- *Patch with one small gland*: only that gland's pixels are valid; the
  rest of the patch is masked out, not filled with that gland's angle.
- *Patch with multiple glands, different orientations*: each region keeps
  its own gland's target; verified visually in every diagnostic panel
  (e.g. `panels/testA_50_diagnostic.png` shows 12 distinct glands with 12
  visibly different axis directions in the same image/patch-generating
  region).

## 6. Mask-quality sanity check (Addendum 4) — (K)

- **Connected-component fragmentation**: 4 / 1530 instances (0.26%) have
  a mask with more than one connected component under an 8-connectivity
  labeling — a single "gland id" occasionally corresponds to two disjoint
  blobs. Rare, but present; these are not separately excluded by the
  current rules (fragmentation is not one of the three implemented
  exclusion criteria) — flagged here as a known, small residual quality
  issue rather than silently accepted as clean.
- **Tiny fragments**: 8 / 1530 instances (0.5%) are below the
  `MIN_GLAND_PIXELS = 20` threshold and excluded outright.
- **Visual spot-check of 15 sampled images**
  (`results_v2/anatomy_targets/panels/*.png`, listed in that directory):
  the large majority look anatomically sound — instance masks track
  visible gland lumens closely, and PCA axes visibly align with the
  elongation seen by eye (e.g. `testA_50_diagnostic.png`). Two specific
  observations worth flagging:
  - `testB_3.bmp` is labeled as **a single gland instance (n=1)** despite
    the source image visibly containing several distinct glandular
    lumens; the resulting single mask is an irregular, sprawling shape
    that appears to merge what looks like multiple structures, and its
    single PCA axis (nearly horizontal, spanning almost the full image)
    is not a meaningful description of any one tubular gland. This is
    exactly the kind of case that should NOT be trusted as a "ground
    truth" orientation — it is retained in the pipeline (nothing here is
    GlaS-annotation-specific enough to build an automatic detector for
    it) but is documented as a concrete example of target unreliability
    on this dataset.
  - `train_35.bmp` (visibly a higher-grade / more irregular sample)
    contains large, fused, irregularly-shaped epithelial sheets rather
    than clean discrete tubular glands. A single elliptical/PCA
    description is a much cruder approximation of "orientation" here than
    for a compact, regular benign gland — this matters because
    malignant/irregular morphology is exactly the regime the eventual
    disease-comparison analysis (Phase 2, secondary/exploratory only)
    would care about, so target reliability should not be assumed to be
    uniform across benign vs. malignant patches.
  - No cases of obviously duplicated or contradictory labeling (e.g. two
    different ids covering the same physical region) were observed in the
    15-image sample.

This is a documented caveat on precision, analogous in spirit to Phase 1R's
rendering-noise floor: it establishes what the target can and cannot
currently claim, not a re-annotation of the dataset.

## Closing note on terminology

Per instruction, this document and the code consistently refer to the
output of this pipeline as an **annotation-derived anatomical orientation
target**. Its correspondence to true underlying tissue architecture is
plausible (it is derived from expert pathologist gland segmentations, not
from image gradients or any model) but has not been independently
validated here, and the mask-quality/fragmentation/merging findings above
are reasons for measured, not full, confidence in it as a "ground truth."
