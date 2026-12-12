# Controlled paired versus multimodal DE/NDE campaign

## Audit and decision

The authoritative historical results are under `results/clusterprep/{cnn,image_cnn,fusion,dual_encoder_cnn,dual_ssn,dual_encoder_ssn}` beneath the project root. This includes the SSN completion runs from November/December 2026. The generator matches folds by saved membership, not by scores or directory position (except chronological SimpleCNN runs defining fold numbers 0–4).

All six architectures have **identical paired train, validation and test membership in all five folds**. The test folds partition the 85 paired clusters exactly once. The historical multimodal runs have 41–42 total test clusters; their paired subsets match these folds, but their radio-only test observations are not retained in the controlled test set.

[The machine-readable audit](../configs/controlled_de_nde/audit.json) identifies every original saved configuration, split, checkpoint and prediction file, with SHA256 checksums and source fingerprints. [The source index](controlled_de_nde_sources.md) gives direct links. Historical authoring templates are in [the CV configuration directory](../configs/cv/); saved run configurations take precedence because they record the executed settings. [The former analysis](../../plot_scripts/plot_pair_multimodal.py) matched paired test subsets and used a heuristic corrected resampled test.

The paired split compatibility check passes for all 30 runs. After resolving omitted configuration defaults, each original multimodal configuration has the same scientific parameters as its paired counterpart. However, the historical library fingerprints differ from the current implementation, including across the later SSN runs. Scientific code equivalence and historical cache provenance cannot be established from configuration equality alone. Consequently **all 30 paired and all 30 multimodal experiments are scheduled for rerun**, using the same current source. No original results or checkpoints are overwritten. The generator records a per-run reuse decision and only allows reuse when source fingerprint, required artifacts and completion status agree. Historical results remain reference evidence, not controlled rerun results.

One concrete compatibility issue: the earliest DualSSN metadata requests MixUp, whereas the existing current trainer disables MixUp for models using precomputed scattering. The authored setting is preserved, the existing runtime behavior is unchanged, and analysis checks the resulting effective configuration. This is another reason not to combine historical and new scores without demonstrating equivalence.

The separate `cscs_de_nde_radio_pair` bundle is a radio-only ablation with an adapter zeroing X-ray intensity; it is **not** used here. This campaign uses the ordinary RAW + CHANDRA input path and the actual `dual_encoder_cnn`, not `multi_encoder_cnn`.

## Frozen protocol

| Fold | Paired train / validation / test | Multimodal train / validation / test |
|---|---|---|
| 0 | 55 / 15 / 15 | 150 / 42 / 15 |
| 1 | 55 / 14 / 16 | 152 / 39 / 16 |
| 2 | 49 / 17 / 19 | 139 / 49 / 19 |
| 3 | 49 / 19 / 17 | 136 / 54 / 17 |
| 4 | 49 / 18 / 18 | 138 / 51 / 18 |

[protocol.json](../configs/controlled_de_nde/protocol.json) stores cluster IDs, labels, modality presence, all assignments, class counts and run identities. Every one-experiment configuration embeds the same explicit split lists through the existing `split.splits` API. Thus no new training split implementation is needed and no fold is regenerated at launch.

For each fold, sort the 122 radio-only keys and use `sklearn.model_selection.train_test_split`, stratifying by DE/NDE, with seed `42000 + fold`. The radio-only validation fraction is the preserved paired validation count divided by the paired train-plus-validation count. Integer rounding follows scikit-learn. Radio-only clusters are all assigned to train or validation independently per fold. All paired assignments remain unchanged. The same extended split is used for all architectures. Because radio-only validation also changes, the estimand is the effect of expanded training **and model selection**, not a pure training-size intervention.

Assertions check cohort size, unique parent IDs, class presence, disjointness, exact coverage, unchanged paired assignments, identical tests and exhaustive OOF coverage. An augmented alias carrying a test parent ID is rejected. Only original FITS keys enter the frozen partitions. Existing training augments only training data after splitting; validation and test remain unaugmented. Every RAW and CHANDRA input is hashed in [inputs.json](../configs/controlled_de_nde/inputs.json). Live discovery was checked against historical labels and modality presence, and input sizes against saved signatures. Historical signatures contain size/mtime, not content hashes, so exact historical byte identity cannot retrospectively be proved. New hashes freeze the rerun inputs.

## Configuration preservation

[The generator](../scripts/controlled_de_nde.py) constructs both strategies from each architecture/fold's saved paired configuration and resolves defaults using the existing `ExperimentConfig`. All use seed 42, 128-pixel images, width 16, 200 maximum epochs, batch size 16, learning rate 0.00005, weight decay 0.1, label smoothing 0.1, balanced class weights, OneCycle schedule (maximum factor 3, warmup 0.3), gradient clipping 1, validation-loss selection and patience 50. Rotation/flip augmentation, normalization and architecture-specific settings are retained. Epoch counts and early stopping are preserved; additional observations therefore imply more optimizer steps, as intended for this dataset-size comparison.

ImageCNN retains hidden and classifier widths 32. DualEncoderSSN retains `J=2`, `L=8`, `max_order=2`. Other constructor defaults are unchanged. The original SSN settings and existing automatic MixUp disabling are preserved. The new configs explicitly use CUDA and eager execution (`use_compile=false`), consistent with the existing HPC migration baseline. No AMP, TF32, batch-size changes, transfer learning, new preprocessing or model adapters are introduced. Worker-local caches are provided by the existing campaign infrastructure.

Only campaign scripts, generated configurations, documentation and tests were added. The training pipeline and former analysis are unchanged. Existing unrelated workspace edits are untouched.

## Reproduce and validate locally

Run from the parent project directory (`PH_Project_I`), using its existing environment:

```bash
export PYTHONPATH="$PWD/clusterprep/src${PYTHONPATH:+:$PYTHONPATH}"
.venv/bin/python clusterprep/scripts/controlled_de_nde.py verify \
  --project "$PWD" --output "$PWD/clusterprep/configs/controlled_de_nde"
.venv/bin/python -m pytest clusterprep/tests/test_controlled_de_nde.py \
  clusterprep/tests/test_hpc_performance.py -q
```

To reproduce generation into a new directory (the command refuses overwrites):

```bash
.venv/bin/python clusterprep/scripts/controlled_de_nde.py prepare \
  --project "$PWD" --output "$PWD/clusterprep/configs/controlled_de_nde_reproduced" --seed 42000
```

Keep the supplied bundle frozen for the campaign. [checksums.json](../configs/controlled_de_nde/checksums.json) covers every generated JSON except itself. Archive the source snapshot and environment with results; the analysis rejects a changed training-library fingerprint.

## Daint deployment and exact launch commands

Reuse the established [HPC deployment](../hpc/README.md) and [performance workflow](../hpc/PERFORMANCE.md). Transfer the updated source, this configuration bundle and the original classified RAW/CHANDRA inputs using the existing relocation profile. No historical checkpoints are needed for these 60 from-scratch reruns. Maintain the project-relative dataset layout and install the package with scattering and analysis dependencies in the validated CUDA environment.

The existing site-specific values must be set: `CLUSTERPREP_PROJECT_ROOT` (deployed parent project), `CLUSTERPREP_PATHS` (validated relocation JSON), `PYTHON_BIN` (target Python), `UENV_VIEW` (view actually provided by the target uenv), `CPUS_PER_RUN` and `MEMORY_PER_RUN` (validated per-worker resources), and `CAMPAIGN_OUTPUT` (fresh absolute output directory). The launcher defaults to the repository's Daint account `c39`, partition `normal`, and uenv `pytorch/v2.14.1:v1`; override `CSCS_ACCOUNT`/`CSCS_UENV` for your allocation. The exact view, mounted paths and memory limits cannot be verified from this local workspace. Do not treat local dry-run resource values as measured GPU requirements.

On Daint, after those environment variables are assigned, run:

```bash
export MPLBACKEND=Agg
export PYTHONPATH="$CLUSTERPREP_PROJECT_ROOT/clusterprep/src${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON_BIN" "$CLUSTERPREP_PROJECT_ROOT/clusterprep/scripts/controlled_de_nde.py" verify \
  --project "$CLUSTERPREP_PROJECT_ROOT" \
  --output "$CLUSTERPREP_PROJECT_ROOT/clusterprep/configs/controlled_de_nde"

# Preview all six node allocations and their ten jobs each; never submits.
bash "$CLUSTERPREP_PROJECT_ROOT/clusterprep/hpc/scripts/launch_controlled_de_nde.sh" --dry-run

# Only when you choose to submit: same command, explicit submission flag.
bash "$CLUSTERPREP_PROJECT_ROOT/clusterprep/hpc/scripts/launch_controlled_de_nde.sh" --submit
```

You can append a single model key (`cnn`, `image_cnn`, `fusion`, `dual_encoder_cnn`, `dual_ssn`, `dual_encoder_ssn`) to either command to stage the campaign. Each architecture requests one node with **four independent one-GPU workers**, 12 hours per allocation, and a conservative 2-hour per-run limit. Ten runs require at most three scheduling waves at that budget. These are scheduling limits, not claims of measured runtime. The original 200-epoch/early-stopping policy is unchanged. Check a pilot's walltime and peak memory before production; if limits need adjustment, version the campaign manifests and regenerate their checksum inventory before use. Four RAM/CPU slices must fit the node. Each job gets a private cache; SSN preprocessing may make memory and startup time significant.

Before production, use the existing allocated-node `validate-env --device cuda`, `smoke --device cuda`, and profiling workflow to validate the selected uenv and resources. This task ran no CUDA training. The existing launcher uses exclusive `srun` steps, validates exactly one visible GPU per worker, saves requests/provenance and source hashes, and records completion, failure, timeout and not-started jobs. A timeout is not a usable result. Never reduce epochs to make failed scientific runs fit a scheduling budget.

For a retry, use a fresh output directory and the original saved plan inside a new allocation:

```bash
"$PYTHON_BIN" -m clusterprep.hpc campaign "$PREVIOUS_ATTEMPT/plan.json" \
  --output "$RETRY_OUTPUT" --retry-failed "$PREVIOUS_ATTEMPT/summary.json" --dry-run
# In a new compatible allocated node, remove --dry-run to execute the retry queue.
```

No jobs have been submitted by this task.

## Result analysis and publication exports

After collecting all runs, execute:

```bash
"$PYTHON_BIN" "$CLUSTERPREP_PROJECT_ROOT/clusterprep/scripts/analyse_controlled_de_nde.py" \
  --protocol "$CLUSTERPREP_PROJECT_ROOT/clusterprep/configs/controlled_de_nde" \
  --project "$CLUSTERPREP_PROJECT_ROOT" \
  --results "$CAMPAIGN_OUTPUT" \
  --output "$CAMPAIGN_OUTPUT/analysis"
```

Multiple results roots can follow `--results`. Missing, incomplete or duplicate runs cause failure. For duplicate retries, pass `--run-map selected_runs.json`, a JSON object mapping job IDs to explicitly selected absolute run directories; select on completion/protocol validity, never test score. All 60 runs are required. The script checks complete train/validation/test membership, effective scientific configuration, source fingerprint, test IDs, label convention, valid probabilities and unique predictions before comparing anything.

[The analysis script](../scripts/analyse_controlled_de_nde.py) exports:

- `fold_metrics.csv`: 60 individual scores and train/validation/test counts.
- `summary.csv`: macro-F1 mean and sample SD (`ddof=1`) over the five folds.
- `paired_differences.csv` and `difference_summary.csv`: 30 multimodal-minus-paired differences and their descriptive summaries.
- `out_of_fold_predictions.csv`: probabilities, labels, predictions, fold and parent cluster IDs (85 per model/strategy).
- `test_clusters.csv`: the 85 test IDs, labels and fold assignments.
- `table4.tex`: replacement Table 4 with means, SDs and paired differences.
- `figure5.pdf` / `figure5.png`: replacement Figure 5, connecting each paired score to its matched multimodal score and showing fold means.
- `statistical_assessment.md`: interpretation and inference limitations.

No new experimental scores or publication figures are fabricated before training. Export rendering was tested with synthetic predictions in a temporary test directory; these are not scientific outputs.

The corrected resampled t-test is **not justified here by the old correction**. Paired training has 49–55 observations, whereas multimodal training has 136–152; radio-only observations recur across folds and validation composition differs. Neither the paired test/train ratio, the multimodal ratio nor their average supplies a derived covariance correction for these differences. Five overlapping CV fits are not five independent experiments, and four nominal degrees of freedom give weak evidence about a macro-F1 sampling distribution. SDs describe fold variability, not inferential uncertainty. No corrected confidence intervals, p-values, significance stars, naive paired t-test or replacement permutation significance claims are exported. A defensible inferential study requires a prespecified design with additional repetitions and dependence handling or independent external evaluation.

## Validation performed locally (2026-12-12)

- Eight controlled-protocol tests passed, including reproducible extensions, all-six split equality, CLI forwarding of explicit splits, parent-alias leakage rejection, complete synthetic exports, altered training partitions, missing predictions, changed labels and ambiguous retries (some tests cover multiple assertions).
- Eighteen existing HPC performance/launcher tests passed; combined initial run was 24 tests, followed by the final eight-test protocol run after adding two rejection cases.
- All 60 generated configurations were accepted by `ExperimentConfig`. Normalized original paired/multimodal scientific configuration comparisons reported no differences.
- Independent generation into a temporary directory reproduced all configuration bytes, split assignments, audit and input hashes. The split-library version is recorded for reproducibility.
- Generated artifact checksums and RAW/CHANDRA content hashes verified; current training-library fingerprint verified against the frozen protocol.
- Shell syntax and all six four-worker campaign dry runs passed without invoking submission. Local preview used illustrative 8-CPU/100G slices and a placeholder view; these were not measured or validated on Daint.
- Synthetic Figure 5 was visually inspected and the LaTeX table inspected. Synthetic outputs remain outside the campaign and are not publication results.
- No Slurm submission, production training or CUDA validation was performed.
