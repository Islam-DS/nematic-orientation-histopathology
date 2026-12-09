# Phase 2 anatomical target — mathematical definition

Status: design/spec document, no model training performed. This defines the
**annotation-derived anatomical orientation target**, not a "ground truth
tissue orientation field" — its validity as a proxy for true tissue
architecture is not established by this document (see spec doc, item D).

## 1. Per-gland principal axis (covariance / PCA)

For gland instance `g` with pixel coordinates `{(row_i, col_i)}`, convert to
standard math `(x, y) = (col, row)` (x = column, y = row-down, matching the
convention verified throughout `code_v2/nematic_math.py` and the Phase 1/1R
work — NOT the row/col-swap pitfall documented in `code/math_utils.py`,
which was specific to `skimage.feature.structure_tensor`'s own internal
axis order and does not apply here since we build the covariance matrix
ourselves).

Coordinates are computed from the gland's mask **in the full, unpatched
GlaS image** (see spec doc, Addendum 1 compliance) — never from a
patch-cropped view.

```
C = Cov([x_i, y_i])   (2x2, sample covariance over all pixels of gland g)
C v_k = lambda_k v_k,   lambda_1 >= lambda_2 >= 0   (eigendecomposition)
phi_g = atan2(v1_y, v1_x) mod pi
```

`mod pi` because eigenvectors are only defined up to sign (`v1` and `-v1`
are both valid principal-axis solutions) — this is exactly the head-tail
symmetry `phi === phi + pi` the task specifies, and it falls out of the
eigendecomposition for free rather than needing to be imposed separately.

## 2. Nematic tensor and the (q1, q2) convention

Given director `u_g = [cos(phi_g), sin(phi_g)]`, the task specifies:

```
Q_g = S_g * (u_g u_g^T - 0.5 * I)
```

Expanding with double-angle identities (`cos^2(phi) - 0.5 = 0.5 cos(2phi)`,
`cos(phi)sin(phi) = 0.5 sin(2phi)`, `sin^2(phi) - 0.5 = -0.5 cos(2phi)`):

```
Q_g = (S_g / 2) * [[ cos(2phi_g),  sin(2phi_g)],
                    [ sin(2phi_g), -cos(2phi_g)]]
```

**Convention note (documented to avoid a silent factor-of-2 bug later):**
Phase 1 / Phase 1R's model output and `code_v2/nematic_math.py` use the
convention `Q = [[q1, q2], [q2, -q1]]` with `(q1, q2) = S*(cos 2phi, sin
2phi)` directly (no extra 1/2 factor). To keep the Phase 2 target
numerically consistent with the model's own output type (so an L2 loss
between predicted and target `(q1, q2)` is meaningful without a hidden
rescaling), **we define the operational target as**:

```
q1_g = S_g * cos(2 * phi_g)
q2_g = S_g * sin(2 * phi_g)
```

i.e. `Q_g` (this doc's tensor, matching the task's specified formula) equals
`0.5 * [[q1_g, q2_g], [q2_g, -q1_g]]` (our code's tensor). This is a pure
normalization choice — it does not change `phi_g` or the *ratio* between
`q1_g` and `q2_g`, only an overall scale factor, and matches the convention
already unit-tested in `code_v2/nematic_math.py` and used by `NematicNet`.
`anatomy_targets.py` implements `phi_S_to_q` from that same module rather
than re-deriving it, so there is exactly one definition of this mapping in
the codebase.

## 3. Two independent anisotropy measures for S_g

### 3a. Covariance-eigenvalue anisotropy (pixel-mass based)

```
S_g^cov = (lambda_1 - lambda_2) / (lambda_1 + lambda_2 + eps)
```

Numerically appropriate: `lambda_1 >= lambda_2 >= 0` always (covariance
eigenvalues), so `S_g^cov in [0, 1)`, well-defined even as `lambda_2 -> 0`
(perfectly linear/degenerate mass distribution, S->1) and as `lambda_1 ->
lambda_2` (isotropic, S->0). `eps` (1e-8) only guards the pathological
`lambda_1 = lambda_2 = 0` case (a single-pixel "gland", which is separately
excluded on minimum-size grounds — see spec doc).

### 3b. Contour-ellipse-fit anisotropy (boundary-shape based, independent source)

Per Addendum 3: a measure derived from `lambda_1, lambda_2` is not
independent information, however it's algebraically packaged. We instead
fit an ellipse to the gland's **boundary contour** via OpenCV
(`cv2.findContours` + `cv2.fitEllipse`, a direct least-squares fit to
boundary points, not to pixel mass):

```
(center, (MA, ma), theta) = cv2.fitEllipse(largest_contour(mask_g))
S_g^contour = (MA - ma) / (MA + ma + eps)
phi_g^contour = deg2rad(theta) mod pi   (with the OpenCV-angle axis-convention
                                          correction verified in
                                          test_anatomy_targets.py, analogous
                                          to the earlier skimage-axis-order
                                          verification pattern)
```

This genuinely disagrees with the covariance measure for concave/annular
shapes (glands with a lumen, common in GlaS) because the contour fit is
driven by the *outer boundary shape*, while the covariance is driven by the
*pixel mass distribution including the hole* — see spec doc section on
agreement/disagreement (item J of the final report).

## 4. Rotation-equivariance proof (analytic)

Claim: if every gland-pixel coordinate is rotated by `alpha` about a common
center, `(q1, q2) -> R(2*alpha) (q1, q2)`.

**Proof.** Let `x_i' = R(alpha) x_i` for all pixels of gland `g` (rotation
about the coordinate origin; a rotation about any other fixed center is
this plus a translation, and covariance is translation-invariant, so WLOG
origin). Then the covariance matrix transforms as

```
C' = Cov(x_i') = R(alpha) Cov(x_i) R(alpha)^T = R(alpha) C R(alpha)^T
```

(standard property of covariance under a linear transform of the data). If
`v` is an eigenvector of `C` with eigenvalue `lambda`, then `R(alpha) v` is
an eigenvector of `C'` with the SAME eigenvalue `lambda`, because

```
C' (R(alpha) v) = R(alpha) C R(alpha)^T R(alpha) v = R(alpha) C v
                 = R(alpha) (lambda v) = lambda (R(alpha) v)
```

using `R(alpha)^T R(alpha) = I`. So the eigenvalues `lambda_1, lambda_2`
(hence `S_g`) are exactly unchanged by rotation, and the principal
eigenvector rotates by exactly `alpha`: `phi_g' = phi_g + alpha (mod pi)`.
Therefore:

```
q1_g' = S_g cos(2(phi_g + alpha)) = S_g[cos(2phi_g)cos(2alpha) - sin(2phi_g)sin(2alpha)]
q2_g' = S_g sin(2(phi_g + alpha)) = S_g[sin(2phi_g)cos(2alpha) + cos(2phi_g)sin(2alpha)]
```

which is exactly `[q1_g', q2_g'] = R(2*alpha) [q1_g, q2_g]`. QED.

This is verified numerically (not just analytically) in
`tests_v2/test_anatomy_targets.py`, by literally rotating synthetic point
clouds and gland-shaped masks and recomputing the PCA target end-to-end —
the proof above only guarantees the *continuous* mathematics; the test
confirms the actual discrete pixel-rasterized implementation matches it to
a small, quantified numerical tolerance (analogous in spirit to Phase 1R's
rendering-floor calibration, but for the target-generation pipeline
specifically, which is a different code path from the model).
