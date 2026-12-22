# Amazon Reviews '23 — Phase 3: Predictive Modeling and Benchmark

**Data Analysis Course Project | Track B: Text and Multimodal Data**

**Research question:** Can review text and structured review/context information predict the recorded number of helpful votes, including for previously unseen reviewers and products?


> **Important:** The original E6 held-out evaluation has already been completed. Do not remove its freeze, change its thresholds, or reset its scoring receipts to run it again. A new development run and a read-only audit of a completed test are different operations.


## 1. Dataset and prediction target

- **Source:** [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/).
- **Categories, in this order:** `Musical_Instruments`, `Video_Games`.
- **Original sample:** 40,000 reviews per category (80,000 total), using reservoir sampling with seed 42. Product metadata are joined using the category-scoped product key.
- **Target:** `helpful_vote`, a nonnegative integer cumulative count in the available dataset snapshot; `helpful_vote_num` is used in the historical notebooks as its cleaned numeric representation.
- **Secondary task:** Detect whether the recorded count is greater than zero.
- **Final evaluation:** E6, a new category-balanced cohort of 12,000 reviews (6,000 per category) sampled outside the entire original 80,000.
- The task is retrospective prediction, **not** a fixed-horizon future-vote forecast, a review-authenticity classifier, a causal estimate, or a direct measure of intrinsic helpfulness. A zero may reflect limited exposure or no voting opportunity.

### Evaluation protocols

| Protocol | Purpose |
| --- | --- |
| E1 chronological | Initial benchmark on historical chronological partitions. |
| E2 reviewer-disjoint | Chronological robustness check with reviewer separation. |
| E3 product-disjoint | Chronological robustness check with product separation. |
| E4 joint-disjoint | Chronological robustness check with both reviewer and product separation. |
| E5 age-balanced joint-disjoint | Main development design: reviewer/product components kept together, publication-time and category strata balanced. |
| E6 new reviewers and products | Frozen final evaluation; excludes original sample rows, known reviewers and product aliases, with a normalized long-body duplicate filter. |

The recorded E5 split contains **56,000 training**, **12,001 validation** and **11,999 reserved test** rows. The E5 reserve was not used for final scoring: the pre-lock audit found 10,230 of its 11,999 reviews had appeared in earlier E1 training or validation. E1–E5 are development history, not independent final performance datasets. E6 uses the same raw corpus but new membership and entities; it is not an external-dataset replication.

## 2. Modeling architecture

Phase 3 evaluates constant median/mean, Ridge, Poisson GLM, HistGradientBoosting and two-stage Hurdle-SGD. Text-only, structured-only and combined feature sets are compared where supported by the model family.

- **Text:** training-fitted sparse word unigram/bigram TF-IDF and engineered review-text descriptors.
- **Structured:** review/rating, verification, calendar and available product/context descriptors under each protocol's feature policy. E5 excludes historical entity counts and the review-age proxy. Image availability/count information is not equivalent to learned image-pixel embeddings.
- **Combined:** separately normalized text and structured blocks. No raw image embeddings are used in the final supervised model.
- **Preprocessing:** fitting of learned transformations is restricted to training or the training part of each internal group fold.

The selected primary model is `hurdle_oof_tuned::text_only`. It minimizes full-population count MAE during training-only OOF selection, rather than optimizing detection recall. Multimodal validation MAE is slightly lower, but the paired difference falls within the predefined practical margin of 0.005 votes/review. The text-only model is retained for parsimony.

| Component | Frozen setting |
| --- | --- |
| Stage 1 | SGD logistic classifier, fitted on all development training reviews; log loss, L2, alpha = 0.00001, unweighted |
| Stage 2 | SGD count regressor fitted only on actual positive-vote training reviews; epsilon-insensitive loss (epsilon = 0, equivalent to absolute error), L2, alpha = 0.001 |
| Count output | If positive probability p >= 0.62, return max(1, s × scaled positive-count prediction); otherwise return 0 |
| Binary screening output | Flag if p >= 0.13; otherwise do not flag |
| Positive-target scale | s = max(1, training-positive 95th percentile); final refit s = 14 |
| Final refit | E5 train + eligible validation (68,001 reviews), excluding reserved E5 and E6 rows |
| Main criteria | Count MAE and independent binary F2; report RMSE, RMSLE, R², precision, recall, AP, ROC AUC, Brier and other diagnostics as applicable |

Both stages use independently fitted preprocessing pipelines. The separate F2 threshold does **not** replace the MAE count gate. The primary model strongly underestimates large recorded counts; a screening flag is not an estimate of vote magnitude.

## 3. Repository layout

Open the **project root**, not an isolated notebook or output directory. The latest 3.3F and 3.4 notebooks specifically look for the helper at `notebooks/phase3_guard.py`.

```text
Data-Analysis-Project/
├── config/
│   └── local_settings.json
├── data/
│   └── raw/
│       ├── Musical_Instruments.jsonl.gz
│       ├── Video_Games.jsonl.gz
│       ├── meta_Musical_Instruments.jsonl.gz
│       └── meta_Video_Games.jsonl.gz
├── notebooks/
│   ├── phase1.ipynb
│   ├── phase2.ipynb
│   ├── phase3_1_AB_protocol_comparison.ipynb
│   ├── phase3_1C_age_balanced_group_disjoint.ipynb
│   ├── phase3_2_supervised_model_benchmark.ipynb
│   ├── phase3_2B_hurdle_model_and_modality_comparison.ipynb
│   ├── phase3_2C_threshold_sensitivity.ipynb
│   ├── phase3_2C_class_weighting.ipynb
│   ├── phase3_2C_probability_calibration.ipynb
│   ├── phase3_2C_MAE_oriented_threshold_selection.ipynb
│   ├── phase3_3_controlled_benchmark_and_uncertainty.ipynb
│   ├── phase3_3D_modality_contribution_and_error_analysis.ipynb
│   ├── phase3_3E_dual_objective_threshold_selection.ipynb
│   ├── phase3_3F_prelock_audit_and_freeze.ipynb
│   ├── phase3_4_verified_E6_20261221.ipynb
│   └── phase3_guard.py
├── src/
│   ├── __init__.py
│   ├── project_paths.py
│   ├── data_io.py
│   ├── cleaning.py
│   ├── features.py
│   ├── diagnostics.py
│   └── ...                         # Other shared Phase 1/2 modules
├── scripts/
│   └── check_setup.py
├── outputs/
│   └── phase3_runs/
│       ├── phase3_1_AB_<run_id>/
│       ├── ...                     # A new timestamped folder for each run
│       ├── v2_benchmark.json       # Handoff written by revised 3.3
│       └── v2_thresholds.json       # Handoff written by revised 3.3E
├── .phase3_e6/                     # Generated private study bundle; preserve locally
├── reports/                        # Recommended location for the benchmark PDF
├── requirements.txt
├── PROJECT_CARD.md
└── README_phase3.md
```

All names above are the current execution filenames, except the illustrative root name and generated-folder placeholders. The full project may include additional Phase 1/2 files and caches.

Older archives may have used `phase3_v2/` or an old `phase3_4_locked_test_evaluation.ipynb`. Do **not** run the old scorer alongside the latest one. Use the revised notebook set and matching helper from the same study, not a combination of older and newer copies. Some inherited error messages still mention `phase3_v2` even though the current code uses `notebooks`.

## 4. Environment installation (local VS Code / Jupyter)

The notebook workflow is CPU-first. No GPU, CUDA, external API, downloaded pretrained visual weights or online model service is required for Phase 3. Several notebooks limit numerical worker threads to four; repeated scans of the full JSONL files, sparse model fitting and group cross-validation are CPU/disk intensive. Allow sufficient free disk space for predictions, models and historical runs, and avoid parallel notebook executions. The actual runtime depends on the machine.

The repository's `requirements.txt` declares common minimum versions, not a full reproducible environment lock. The original freeze records these versions:

| Package | Recorded version |
| --- | --- |
| Python | 3.13.0 |
| NumPy | 2.5.5 |
| pandas | 3.1.1 |
| scikit-learn | 1.9.1 |
| joblib | 1.6.0 |

For exact prospective replay, use the original Python interpreter and recorded package versions; also retain the original environment's complete pip freeze if available. The final guard compares the recorded environment before an unscored replay and may reject a version change. The freeze does not pin every transitive package or OS/BLAS dependency. A clean installation at minimum versions is useful for development but does not guarantee byte-for-byte reproduction.

### Windows (PowerShell)

From the repository root, with the recorded Python interpreter installed:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install ipykernel threadpoolctl
.\.venv\Scripts\python.exe -m pip install "numpy==2.5.5" "pandas==3.1.1" "scikit-learn==1.9.1" "joblib==1.6.0"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m scripts.check_setup
```

These commands use the virtual environment directly, so changing PowerShell's execution policy is not necessary. In VS Code, install the Python and Jupyter extensions and select `.venv\Scripts\python.exe` as the notebook kernel.

### Linux / macOS

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install ipykernel threadpoolctl
.venv/bin/python -m pip install "numpy==2.5.5" "pandas==3.1.1" "scikit-learn==1.9.1" "joblib==1.6.0"
.venv/bin/python -m pip check
.venv/bin/python -m scripts.check_setup
```

Select `.venv/bin/python` as the kernel. VS Code is the canonical local workflow; a cloud notebook runtime may use different paths or installed versions.

The pin commands express the versions found in the **actual manifest**. If your package index or interpreter cannot supply them, restore the original environment or document a new development environment; do not silently substitute versions and claim an identical frozen replay. The commands have not been independently installation-tested against your raw-data environment.

### Verify the data configuration

Place the four original files shown in Section 3 in `data/raw/`. Both plain `.jsonl` and compressed `.jsonl.gz` are supported by the loader. Do not use the report's CSV files as training inputs. The full raw review files are required for E6 sampling/replay, and metadata files are needed for historical/development preprocessing.

The original `config/local_settings.json` is:

```json
{
  "data_roots": [
    "data/raw"
  ],
  "review_paths": {
    "Musical_Instruments": null,
    "Video_Games": null
  },
  "metadata_paths": {
    "Musical_Instruments": null,
    "Video_Games": null
  },
  "output_root": "outputs",
  "sample_size_per_category": 40000,
  "seed": 42,
  "categories": [
    "Musical_Instruments",
    "Video_Games"
  ]
}
```

For a **new development run only**, paths may instead be set in this JSON to point at local data; absolute paths and project-relative paths are supported. If duplicate file matches are detected, explicitly configure the intended sources before starting. Keep the category order, sample size and seed unchanged to reproduce the study.

For the **original frozen study**, preserve the original config byte-for-byte; even reformatting it changes the source hash. Also preserve the exact raw compressed bytes (do not decompress and recompress, reorder, filter, or replace the original files for a frozen replay). The original review-file scans contained 3,017,439 Musical Instruments and 4,624,615 Video Games records.

Run `python -m scripts.check_setup` using the selected environment after the data are installed. This checks file discovery, not full file content or freeze integrity. It must report all four paths. Check the kernel's Python and dependencies:

```python
import sys
import numpy as np
import pandas as pd
import sklearn
import joblib

print(sys.executable)
print(sys.version)
print(np.__version__, pd.__version__, sklearn.__version__, joblib.__version__)
```

## 5. Choose the correct execution mode

### A. Review the submitted results (recommended for the completed study)

Use the executed notebooks, benchmark report and saved final CSVs. If the intact original study is available locally, open the matching `phase3_4_verified_E6_20261221.ipynb`, leave `AUTHORIZE_FINAL_E6 = False` and run the notebook. In the completed state, it checks the saved receipt/result hashes and displays aggregates (rather than rerunning model fitting or reselecting E6 outcomes).

The light report archive contains executed notebooks, aggregate CSVs, manifests and some model files but omits important split and per-row prediction files, raw data and the complete private study bundle. It is sufficient to review the recorded results, **not** to run the full chain without retrieving or rebuilding the omitted artifacts.

### B. Reproduce development from scratch (separate workspace)

1. Back up the entire completed original project, including its `outputs/phase3_runs/`, `.phase3_e6/`, raw data, source, helper, config and matching scorer.
2. Start a **separate clean checkout/copy** of code and config with a new empty run-output area; do not copy completed study state into the new workspace as active state. Preserve the original protected directory intact. Copy or reference the required original datasets without modifying them.
3. Use a fresh kernel per notebook (restart kernel, then Run All from the first cell). Close previous kernels to release memory. Do not set fixed repeated run IDs; the notebooks normally generate timestamped folders.
4. Execute the development notebooks in Section 6, steps 1–11, and retain every required generated artifact.
5. The same study settings should reproduce the recorded development protocol and threshold choices. If selected parameters, split sizes, source identities or thresholds differ, stop and investigate. Do not change the guard constants or select a threshold to force a desired result.
6. If needed, use 3.3F (step 12) to audit and create an outcome-free freeze in the separate workspace. Since the original E6 is already scored, another reconstruction with the same deterministic seed does **not** constitute a new untouched final cohort.

The dated 3.4 scorer is pinned to the original freeze digest and bundle. A newly generated freeze has a new digest and timestamped folder even if training and sampling were deterministic. It is **not** interchangeable with the dated scorer. A genuinely new study would require a separately reviewed and appropriately bound scorer and a genuinely new evaluation cohort, with its plan frozen before any test-outcome access. Do not change the dated scorer's pins to bypass a mismatch or use an older scorer as a workaround.

### C. Resume an interrupted development notebook (before freeze only)

Inspect the last complete run and the failing cell. If an upstream run failed before it produced all required files, finish it or rerun that notebook with a fresh kernel/new run ID in the unfrozen development workspace, then rebuild dependent stages using the new coherent lineage. Partial folders are not valid prerequisites. Check the printed source and destination directories each time. Do not overwrite or hand-edit missing artifacts to pass a guard.

## 6. Canonical notebook execution order

Run the following notebooks **in order** from the project root using your chosen kernel. Steps 1–12 are development/preparation; step 13 is a protected evaluation notebook whose default behavior is verification/read-only reporting. No Phase 3 notebook requires first executing Phase 1 or Phase 2 to create a cached data table: the Phase 3 notebooks reconstruct the relevant sample from the raw sources using the shared modules and configuration.

All output directories below are under `outputs/phase3_runs/` with default settings, unless explicitly noted. `<run_id>` represents a new generated timestamp. File names listed are key outputs, not the entire directory contents; **retain the whole run folders locally**.

| # | Notebook | Prerequisite runs | Key output / what to check |
| --- | --- | --- | --- |
| 1 | `phase3_1_AB_protocol_comparison.ipynb` | Raw data + config + shared source | `phase3_1_AB_<run_id>/`; `phase3_1AB_run_manifest.json`, `phase3_1B_frozen_protocol.json`, `phase3_1A_split_manifest_TARGET_FREE.csv`, duplicate-exclusion and baseline tables. All four protocols feasible. |
| 2 | `phase3_1C_age_balanced_group_disjoint.ipynb` | 3.1A/B + raw data | `phase3_1C_age_balanced_<run_id>/`; E5 split manifest, frozen protocol, run manifest, target-free duplicate flags/exclusions, group and age balance tables. Check 56,000 / 12,001 / 11,999 and zero reviewer/product/component overlap. |
| 3 | `phase3_2_supervised_model_benchmark.ipynb` | 3.1A/B + raw data | `phase3_2_<run_id>/`; `phase3_2_selected_model_metrics.csv`, E1 tuning grid, validation predictions, selection/run manifests, model files. Keep historical metrics separate from E5. |
| 4 | `phase3_2B_hurdle_model_and_modality_comparison.ipynb` | 3.1C + raw data | `phase3_2B_hurdle_<run_id>/`; `phase3_2B_model_selection.json`, `phase3_2B_run_manifest.json`, comparison and stage diagnostics, `phase3_2B_validation_predictions.csv`, baseline metrics, `models/hurdle_*.joblib`. |
| 5 | `phase3_2C_threshold_sensitivity.ipynb` | 3.2B | `phase3_2C_threshold_sensitivity_<run_id>/`; `phase3_2C_run_manifest.json`, threshold sweep/operating-point tables, `phase3_2C_exploratory_recall_candidates.csv`, plots. Required by steps 6 and 7. |
| 6 | `phase3_2C_class_weighting.ipynb` | 3.1C, 3.2B, threshold sensitivity + raw data | `phase3_2C_class_weighting_<run_id>/`; run manifest, OOF probabilities and fold audit, primary validation results, weight comparisons and models. |
| 7 | `phase3_2C_probability_calibration.ipynb` | 3.1C, 3.2B, threshold sensitivity + raw data | `phase3_2C_probability_calibration_<run_id>/`; run manifest, calibration metrics/fold audits, probability and reliability diagnostics. |
| 8 | `phase3_2C_MAE_oriented_threshold_selection.ipynb` | 3.2B and its recorded 3.1C run + raw data | `phase3_2C_MAE_oriented_threshold_selection_<run_id>/`; `solution4_run_manifest.json`, `frozen_thresholds_before_validation.json`, `training_oof_predictions.csv`, `validation_predictions.csv`, OOF selection tables and models. |
| 9 | `phase3_3_controlled_benchmark_and_uncertainty.ipynb` | Solution 4 and its recorded 3.2B/3.1C runs + raw data | `phase3_3_controlled_benchmark_uncertainty_<run_id>/`; selection/run manifest, OOF/validation predictions, candidate metrics, component-bootstrap tables, fold/warning audits, model bundles. Writes `v2_benchmark.json` in the run root. |
| 10 | `phase3_3D_modality_contribution_and_error_analysis.ipynb` | 3.3 + recorded 3.1C + raw data | `phase3_3D_modality_error_analysis_<run_id>/`; `phase3_3D_analysis_manifest.json`, `modality_contribution_summary.csv`, error taxonomy, subgroup/positive-tail diagnostics and figures. No model retuning. |
| 11 | `phase3_3E_dual_objective_threshold_selection.ipynb` | 3.3 + recorded 3.1C | `phase3_3E_dual_objective_threshold_<run_id>/`; `phase3_3E_dual_objective_threshold_manifest.json`, OOF threshold sweep, selected operating points, validation detection export and count summary. Writes `v2_thresholds.json`. Check count gate 0.62 and independent F2 gate 0.13. |
| 12 | `phase3_3F_prelock_audit_and_freeze.ipynb` | Revised 3.3E handoff and matching 3.3/3.1C/3.1A/B artifacts, raw files, helper and source | Creates root `.phase3_e6/` with `freeze.json` and a private bundle. Check E5 refit rows = 68,001; E6 rows = 12,000; no known entity matches; no E6 labels selected. Stop before outcome evaluation. |
| 13 | `phase3_4_verified_E6_20261221.ipynb` | Original matching 3.3F freeze and helper; for preflight, complete original raw inputs and upstream artifacts | In an intact completed study, read and verify existing receipts and five `final_*.csv` reports. In an unscored original study only, preflight then optionally perform the single authorized evaluation. Never rerun to improve results. |

Steps 6 and 7 are independent investigations after threshold sensitivity, and 3.2 and 3.2B are different benchmark branches; follow the full listed sequence to reproduce the scientific narrative and all deliverables even where an earlier experiment is not a direct software dependency.

### Upstream run discovery and required handoff files

Most earlier notebooks automatically locate the latest **complete** run of a required prefix, or allow an explicit source directory override in a setup cell. When there are several runs, read the printed paths and inspect their manifests; the latest timestamp alone is not proof that the lineage matches.

For example, in the **unfrozen development copy**, set a setup override to the actual verified prerequisite path if automatic discovery selects the wrong run:

```python
from pathlib import Path
PHASE32C_THRESHOLD_OUTPUT_DIR = Path(
    "outputs/phase3_runs/phase3_2C_threshold_sensitivity_<actual_run_id>"
)
```

Replace the placeholder with the directory created by step 5. Do not invent a directory name or apply an unrelated override. The 3.3D/3.3E notebooks normally follow `v2_benchmark.json`; 3.3F follows `v2_thresholds.json` and verifies the recorded upstream manifest and data hashes. If older hard-coded fallback paths appear in errors, restore the revised handoffs or rebuild the coherent development chain before freezing.

In particular, keep the following artifacts (among others) if another user needs to continue training or perform preflight, not merely inspect the report:

- 3.1A/B: `phase3_1A_split_manifest_TARGET_FREE.csv`, `phase3_1AB_run_manifest.json`, frozen protocol and duplicate audits.
- 3.1C: `phase3_1C_split_manifest_TARGET_FREE.csv`, `phase3_1C_run_manifest.json`, `phase3_1C_frozen_protocol.json`, `phase3_1C_validation_duplicate_exclusions_TARGET_FREE.csv`, `phase3_1C_test_duplicate_flags_TARGET_FREE.csv`.
- 3.2B: original per-row validation predictions, all selected model bundles, baseline metrics and manifests.
- Threshold sensitivity: manifest and exploratory recall table; Solution 4: OOF and validation prediction CSVs and frozen-threshold manifest.
- 3.3: `phase3_3_selection_and_run_manifest.json`, `training_oof_selected_predictions.csv`, `validation_candidate_predictions.csv`, `models/hurdle_oof_tuned__text_only.joblib`, all metrics/paired-bootstrap/fold/warning outputs.
- 3.3E: `phase3_3E_dual_objective_threshold_manifest.json`, `validation_detection_predictions_sample_ids_only.csv`, and the two handoff JSONs at the run root.

Per-row predictions, model files and membership manifests are crucial between notebooks. They are **not optional just because they were excluded from the report archive**.

## 7. Locked test safeguards and verification

### 7.1 Original study identity

The latest verified final evaluation is specifically bound to:

- Notebook: `phase3_4_verified_E6_20261221.ipynb`
- Bundle: `bundle_20261221_102511_453983`
- Freeze digest (SHA-256): `059409981b39067f2f0c6a457fc5bf98736dcabc56ded4f1009576a77fe0efbb`
- Original helper digest: `98df2cd12569a0493c6c2091e3955aedecccf4b4e6e1b791655f21262dd92386`

These values come from the matching saved notebook and freeze/score receipts. They are identifiers of the original study, not values to copy into or overwrite inside another freeze.

The private study directory is created under the **project root**, regardless of the configured output root:

```text
.phase3_e6/
├── .gitignore
├── freeze.json
├── bundle_20261221_102511_453983/
│   ├── model.joblib
│   ├── predictions.csv
│   ├── sampling.csv
│   ├── age_shift.csv
│   ├── ablations.csv
│   ├── E1_E5.csv
│   ├── exposure.csv
│   ├── validation_counts.csv
│   ├── validation_decisions.csv
│   ├── validation_paired_MAE.csv
│   └── validation_ranking.csv
├── score_started.json
├── score_completed.json
├── final_counts.csv
├── final_decisions.csv
├── final_paired_MAE.csv
├── final_ranking.csv
└── final_coverage.csv
```

The last seven files (two receipts and five final CSVs) belong to the completed scoring attempt; they are not created by 3.3F. Freeze `predictions.csv` holds private row locators, probabilities, count outputs and gate/flag decisions, **not E6 outcome labels**. Preserve all original bytes and directory names. Do not publish private row locators, raw reviews or fitted vocabulary/model binaries in Git.

### 7.2 Before scoring (unscored state only)

For historical context, the reviewed scorer required the following sequence for the original unscored study:

1. Complete 3.3F and record the freeze SHA-256 externally with the study record.
2. Keep `AUTHORIZE_FINAL_E6 = False`; run the verified 3.4 notebook in a new kernel.
3. Passing preflight replays source identities, development thresholds, sampling, frozen predictions, model settings and the synthetic reporting checks without obtaining E6 labels. Confirm the printed message `PREFLIGHT PASSED | E6 remains unscored | no receipt written`.
4. Only for the original authorized, still-unscored study, set `AUTHORIZE_FINAL_E6 = True` in the switch cell, run that cell in the **same preflight kernel**, and explicitly enter `SCORE FROZEN E6`. The scorer exclusively creates `score_started.json` **before** reading any E6 outcome. Do not interrupt the scan.
5. Run the saved-results section after completion; restore the authorization switch to `False` before saving.

**This procedure is already complete for the submitted study.** Another reader should use the existing saved results rather than authorize a new attempt.

The reviewed missing-outcome policy evaluates the same frozen cohort using only valid nonnegative integer labels, with no replacements. Limits from the original full-file audit are two invalid/missing labels in Musical Instruments and one in Video Games; exceeding those limits is an incident, not permission to change the cohort. There were **zero** invalid/missing labels in the actual E6 evaluation.

### 7.3 State handling

| State | Required action |
| --- | --- |
| No matching freeze | Restore the correct original bundle for audit; for a genuinely new study, prepare and review a new freeze separately. |
| Unscored freeze | Verification first. Do not open E6 outcomes during development. |
| `score_started.json` exists but `score_completed.json` is absent | Incomplete attempt: stop, preserve every file and document the incident. No retry or alternate scorer. |
| Both receipts and all final CSVs match | Completed: use the read-only outputs and verify hashes; no rescoring. |
| Digest mismatch, changed artifact or orphan results | Fail closed, preserve evidence and restore exact matching files from backup. Never edit a stored digest to make a check pass. |

The freeze protects against accidental outcome access and reuse at the workflow level. It is a logical boundary rather than a physically separate raw-data file or an assurance against deliberate manual access to the mixed source JSONL.

### 7.4 Read-only verification of the released aggregate results

The following standalone Python snippet validates the original freeze bytes and the five aggregate result hashes against the saved receipts without loading raw reviews or retraining. Run it from the original project root (or deliberately point `study` to an exported evidence folder containing the unchanged receipts and CSVs). The complete verification notebook has additional checks; this short check is not a substitute for its unscored preflight.

```python
from pathlib import Path
import hashlib
import json

study = Path(".phase3_e6")   # for a read-only export, set this to its evidence directory
expected = "059409981b39067f2f0c6a457fc5bf98736dcabc56ded4f1009576a77fe0efbb"

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

freeze_hash = sha256(study / "freeze.json")
started = json.loads((study / "score_started.json").read_text(encoding="utf-8"))
completed = json.loads((study / "score_completed.json").read_text(encoding="utf-8"))
freeze = json.loads((study / "freeze.json").read_text(encoding="utf-8"))

if not (freeze_hash == expected == started["freeze_sha256"] == completed["freeze_sha256"]):
    raise RuntimeError("Freeze mismatch. Preserve the original artifacts.")
if started["protocol"] != "E6_new_reviewers_and_products" or freeze["rows"] != 12000:
    raise RuntimeError("Unexpected original study.")
if started["amendment"] != completed["amendment"] or completed["n"] != 12000:
    raise RuntimeError("Unexpected scoring receipt.")
required = {
    "final_counts.csv", "final_decisions.csv", "final_paired_MAE.csv",
    "final_ranking.csv", "final_coverage.csv"
}
if set(completed["results"]) != required:
    raise RuntimeError("Unexpected result manifest.")
for filename, digest in completed["results"].items():
    if sha256(study / filename) != digest:
        raise RuntimeError(f"Changed result: {filename}")
    print("Verified", filename)
print("Original E6 aggregate results verified; no labels accessed or models refitted.")
```

## 8. Expected benchmark checkpoints — recorded run


### Controlled E5 validation (3.3)

| Candidate | MAE | RMSE |
| --- | ---: | ---: |
| Constant median | 1.160237 | 6.863217 |
| Hurdle structured-only | 1.159373 | 6.854406 |
| **Hurdle text-only (selected)** | 1.139611 | 6.722241 |
| Hurdle multimodal | 1.138216 | 6.720301 |

Training contains 73.3089% zero counts and validation 73.1606%. The count gate identifies 553 of 3,221 validation positives (recall 0.171686); the independent F2 gate identifies 2,889 (recall 0.896926). The latter flags 8,659 of 12,001 validation reviews. The gate change is screening-only and leaves count MAE unchanged.

Phase 3.3 uses four-fold group OOF selection and 2,000 paired component bootstrap draws. The 151 logged controlled fits report zero convergence warnings. Earlier historical Poisson warnings remain part of the recorded benchmark. For the Phase 3.3D redundant bootstrap-fraction orientation issue, rely on the original 3.3 signed paired differences and correctly oriented intervals, as documented in the report.

### Final E6 locked count benchmark (3.4)

All 12,000 frozen reviews were scored, including 3,923 with positive votes. The final median baseline is 0.

| Model | MAE ↓ | RMSE ↓ | RMSLE ↓ | R² ↑ |
| --- | ---: | ---: | ---: | ---: |
| Median | 1.080583 | 3.779164 | 0.761961 | -0.089036 |
| **Text-only hurdle (frozen primary)** | 1.043299 | **3.596728** | 0.697380 | **0.013571** |
| 0/1 at p >= 0.50 | **1.031167** | 3.671126 | **0.678115** | -0.027660 |
| 0/1 at p >= 0.62 | 1.045917 | 3.707414 | 0.709245 | -0.048076 |

The primary model improves MAE by approximately 3.45% relative to the median. However, the simple 0/1 baseline at 0.50 obtains lower test MAE, with paired comparator-minus-hurdle difference -0.012132 (95% interval [-0.022204, -0.002338]). Report this result transparently; do not use E6 to replace the frozen primary model.

### Final E6 binary screening

| Rule | TP | FP | FN | TN | Precision | Recall | F2 | Flagged share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Count gate 0.62 | 599 | 183 | 3,324 | 7,894 | 0.765985 | 0.152689 | 0.181802 | 0.065167 |
| F2 screening gate 0.13 | 3,528 | 5,477 | 395 | 2,600 | 0.391782 | 0.899312 | 0.714257 | 0.750417 |
| Flag all | 3,923 | 8,077 | 0 | 0 | 0.326917 | 1.000000 | 0.708327 | 1.000000 |

AP = 0.590296, trapezoidal PR AUC = 0.590178, ROC AUC = 0.737134 and Brier score = 0.188368. The separate screening rule increases recall at the cost of substantially more false positives and workload. The model still has low count-gate recall and strong underprediction of the positive tail. Neither the screening threshold nor these final numbers should inform further development on E6.

**Sources:** `validation_candidate_metrics.csv`, `validation_detection_operating_points.csv`, `fit_warning_audit.csv`, `final_counts.csv`, `final_decisions.csv`, `final_paired_MAE.csv`, `final_ranking.csv`, `final_coverage.csv`, and the matching freeze and scoring completion receipt.

## 9. Storage, safe cleanup and reproducibility

| Item | Recommendation |
| --- | --- |
| `config/`, `src/`, `scripts/`, notebooks/helper, `requirements.txt` | Keep. These are execution sources. |
| Original `data/raw/` | Keep exact originals locally (and back them up). Can be large; do not commit raw data. |
| Previous Phase 1/2 notebooks, reports and outputs | Keep as previous-phase deliverables; Phase 3 development does not require deleting them. |
| `outputs/phase3_runs/` and both handoff JSONs | Preserve entire folders used by the frozen study. In a separate, never-frozen development copy, obsolete/unreferenced or incomplete folders may be archived outside the active run root after verifying they are not prerequisites. |
| `.phase3_e6/` and receipts | Preserve in its entirety; never delete, reset, overwrite or regenerate it to enable another attempt. Store a local protected backup. |
| `.venv/`, `__pycache__/`, `.ipynb_checkpoints/` | Generated environment/cache files; normally excluded from Git. Recreate only where appropriate. Preserve/reconstruct the original interpreter and dependency versions for a frozen replay. |
| Aggregate report outputs/PDF | Retain approved nonprivate deliverables and their provenance. Copy approved aggregate CSVs to a separate reporting location if submitting them, without altering originals. |

Never clean an existing completed study as a first step in an execution guide. Do not overwrite `v2_benchmark.json` or `v2_thresholds.json` inside the frozen original project. Revised 3.3 and 3.3E actively refuse to rerun when a freeze exists, intentionally.


## 10. Submission and Git tag

Phase 3 deliverables:

- Complete benchmark report, including experimental rationale, baseline/main-model tables, uncertainty, limitations and E6 interpretation.
- All revised training/evaluation notebooks and the matching helper/source/config.
- Hyperparameter and configuration records (tuning grids, selected candidates, manifests, and frozen parameters). Include approved aggregate output evidence and retain the original receipts/private bundle locally.
- This execution guide.
- Git tag `phase-3` on the intended verified submission commit.

The repository's existing ignore file excludes `data/raw/`, `outputs/`, virtual environment and cache files. The helper also creates an ignore file inside its private directory. For additional protection, ensure the root `.gitignore` includes:

```gitignore
/.phase3_e6/
```


## 11. Reproducibility boundary

For new experiments, use separate development data and a new protected evaluation cohort; retain the completed E6 report as historical evidence rather than treating an already-scored sample as untouched.

Cloning the GitHub repository provides the code required to
reproduce the Phase 3 development experiments, once the dataset
and dependencies are installed. The `.phase3_e6/` directory is
intentionally excluded from version control to protect the
locked-test evaluation.

Verification of the original final evaluation requires the
matching private frozen artifacts, which are preserved locally
and can be provided to authorized evaluators upon request.