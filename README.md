# Context-Matched Rotation-Equivariant Networks for Dense Gland-Orientation Estimation in Histopathology Images

Code, protocols and derived data for the manuscript of the same title (Md. Mahbubul Islam, Al-Farabi
Kazakh National University; under review).

## 1. What the study found

Gland orientation is an axis (θ and θ+π are the same), so it is described by a symmetric, traceless
rank-2 tensor (a nematic Q-tensor). The study trains D8 rotation-equivariant networks whose output is
typed as this tensor, against a reference computed only from GlaS gland-instance masks, and evaluates
them with criteria fixed before training (Glass's Δ for angular correspondence and tensor similarity,
Pearson r for order magnitude).

- **A compact equivariant network (21-px receptive field) did not learn gland orientation**
  (angular Δ = 0.05), because the median gland is about 180 px long. This was the project's first,
  negative result (stages 1–28; see Section 6).
- **A context-matched equivariant model** (receptive field 109 px on half-scale input = 218 native px)
  **met all three criteria in all five seeds**, again in all five seeds on a patient-disjoint
  partition, and at image level on external CRAG in two of three seeds (patch-level agreement weaker).
- A receptive-field sweep and a dilated network of fixed depth and parameter count show that the
  receptive field explains most of the gain.
- **An ImageNet-pretrained ResNet-18 with a large receptive field was at least as accurate.** The
  equivariant model's advantages are rotation consistency (median change after a 90° rotation 2.7°,
  and 0.006° with a centred sampling grid, against about 10° for ResNet-18 and 35–45° for augmented
  plain networks) and 80× fewer parameters, not accuracy and not speed.
- Even-sized inputs break exact equivariance of strided networks; a centred-grid test and readout
  restore it.
- In a test specified before training, the compact network learned the orientation of PanNuke nuclei,
  which fit inside its receptive field.

The manuscript's Limitations section lists what these results do not show (no pathologist review of the
reference, CRAG from the same institution as GlaS, the proposed receptive field is adequate rather than
optimal, and others).

## 2. Datasets (none are redistributed here)

| Dataset | Role | Included? |
|---|---|---|
| **GlaS** | Training and held-out evaluation | No. Obtain from the original GlaS challenge source under its terms. |
| **CRAG** | External evaluation without retraining | No. Licence terms could not be verified; treat as not redistributable. |
| **PanNuke** | Nuclei-orientation test (pre-specified) | No. Obtain from its original source under its terms. |
| **PANDA** (Radboud subset) | Annotation-compatibility pilot only (10 cases) | No. |

`data_manifests/` contains only this project's own derived GlaS split and de-identified patient-ID
manifest.

## 3. Repository structure

```
README.md, LICENSE, CITATION.cff, environment.yml, requirements.txt
src/             all code, stage-numbered (stage1 ... stage33); see Section 6
protocols/       dated written protocols, each written before the experiments it describes were run
scripts/         patient-disjoint multi-seed launcher (compact baseline)
configs/         frozen evaluation-criteria thresholds and model/training configurations
data_manifests/  GlaS split / patient-ID manifest (no images)
supplementary/   Online Resource 1 artifacts (synthetic benchmark: results JSON, config, checkpoints, plots)
figures/, analysis/, manuscript/   material from the first (negative-result) version of the study,
                                   kept as a record; the current manuscript supersedes it
```

## 4. Installation

```bash
pip install -r requirements.txt      # Python 3.11, PyTorch 2.6.0, escnn 1.0.11
```

The work was run on one NVIDIA RTX 3050 (6 GB) laptop GPU. A CPU build of PyTorch also runs the code,
more slowly. Shell launchers in `src/` and `scripts/` use `${PY:-python}`; set `PY` to your interpreter
if needed, and run them from the repository as given (they change to the repository root themselves).

## 5. Protocols

`protocols/` holds the written protocols that fixed each experiment's configuration, arms, seeds and
decision rules before it was run:

| File | Experiments |
|---|---|
| `phase2_target_math.md`, `phase2_target_spec.md` | definition of the mask-derived Q-tensor reference |
| `stage29_context_experiment_protocol.md` | context-matched model and its ablations |
| `stage30_strengthening_protocol.md` | receptive-field sweep, plain/augmented networks, centred-grid test, patient-disjoint run, segment-then-measure baseline, exploratory pathology analysis |
| `stage31_reviewer_protocol.md` | structure tensor, ResNet-18, image-level bootstrap, PanNuke nuclei test |
| `stage32_reviewer2_protocol.md` | dilated network, quarter-scale input, Q-only training, exact lattice transformations, computational cost |

They were not registered in a public registry before the study began; they document pre-specification
of each experiment, not a prospective preregistration of the whole study.

## 6. Reproduction workflow

First obtain the datasets (Section 2). The code then runs in this order; each stage reads earlier
outputs and writes only its own, under `results_v2/`.

**Reference and compact baseline (stages 1–28).** `src/INDEX.md` describes these files.
1. `stage4_generate_targets.py`: build the mask-derived reference from GlaS gland masks.
2. `stage27_build_patch_cache.py`, `stage27_build_patient_disjoint_cache.py`: patch caches.
3. `stage27_train_and_evaluate.py --seed S`: the shared training/evaluation loop; compact baseline,
   five seeds; `scripts/run_patient_disjoint_multiseed.sh` for the patient-disjoint partition.

**Context-matched model and comparisons (stages 29–32).** The runners reuse
`stage27_train_and_evaluate.py` unchanged except for the model constructor.

| Manuscript result | Script(s) |
|---|---|
| Context-matched model and ablations; half-scale cache | `stage29_build_scaled_cache.py`, `stage29_run.py` (`stage29_run_all.sh`), `stage29_context_models.py` |
| CRAG external evaluation | `stage29_crag_c3.py`, `stage29_crag_validate_stream.py` |
| Receptive-field sweep, plain and augmented networks | `stage30_models.py`, `stage30_run.py` (`stage30_run_all.sh`) |
| Centred-grid rotation test | `stage29_parity_check.py`, `stage30_parity_lrf.py`, `stage31_rot90_compare.py`, `stage32_exact_and_cost.py` |
| Patient-disjoint run of the proposed model | `stage30_build_pd_cache.py`, `stage30_run.py` |
| Segment-then-measure baseline | `stage30_seg_baseline.py` |
| Structure tensor | `stage31_structure_tensor.py` |
| ResNet-18 | `stage31_models.py`, `stage31_run.py` (`stage31_run_b2.sh`) |
| Image-level bootstrap | `stage31_bootstrap.py` |
| PanNuke nuclei test | `stage31_pannuke_prepare.py`, `stage31_run_nuclei.py` (`stage31_run_nuclei.sh`), `stage31_nuclei_summary.py`, `stage32_pannuke_collision_check.py` |
| Dilated network, quarter-scale input, Q-only training | `stage32_models.py`, `stage32_run.py` (`stage32_run_all.sh`), `stage32_summary.py` |
| Exploratory pathology analysis | `stage30_pathology.py`, `stage31_orientation_classifier.py`, `stage32_pathology_qo.py` |
| Computational cost, further analyses | `stage32_exact_and_cost.py`, `stage32_analyses.py` |
| Tables and figures | `stage29_compile.py`, `stage29_figures.py`, `stage29_qualitative_figure.py`, `stage30_compile.py`, `stage30_figures.py`, `stage31_figures.py`, `stage32_fig1_targets.py` |

Online Resource 1 (synthetic benchmark) uses `src/run_phase1r_benchmark.py` and the artifacts in
`supplementary/phase1r_artifacts/`.

## 7. Expected outputs

On the same data, the scripts should reproduce the manuscript's pattern: the compact baseline fails the
criteria; the context-matched model meets all three in all five seeds; ResNet-18 meets them with equal or
higher agreement; the centred grid reduces the 90° rotation change of the equivariant model to numerical
precision. Training is not bit-deterministic (no deterministic-algorithm setting was enabled), so
individual numbers can differ slightly from a re-run.

## 8. Licence and access

- No dataset is redistributed; full reproduction requires obtaining the datasets under their own terms.
- The licence for this repository's code is given in `LICENSE`.

## 9. Citation

See `CITATION.cff`. Bibliographic details will be added after publication.
