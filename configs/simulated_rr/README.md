# Simulated radio relics: opt-in radio-only experiment

This study reuses `ClusterDataset`, historical `normalize` with an opt-in full-field radio reduction, the model
registry and `run_experiment` (optimizer, early stopping and best checkpoint).
Existing experiments and preprocessing are unchanged. Install from the package
root with `python -m pip install -e '.[simulated,test]'`.

## Configure and run

Copy [base.json](base.json) to a study configuration **in this directory** and
replace the snapshot `redshift: null` with a value verified from the simulation
catalogue. The supplied example deliberately fails without this value: the local
HDF5 root has no redshift metadata, and notebook values are exploratory. Paths
are relative to the configuration file; relocating it requires adjusting paths.
A redshift of zero cannot be used in a finite-distance observation model.

From the `clusterprep` package root:

```bash
python -m clusterprep.prepare_rr_splits --config configs/simulated_rr/study.json
python -m clusterprep.generate_simulated_rr --config configs/simulated_rr/study.json --fold 0 --experiment A
python -m clusterprep.train_simulated_rr --config configs/simulated_rr/study.json --fold 0 --experiment A
# Generate and train all five folds sequentially:
bash run_simulated_rr_5folds.sh configs/simulated_rr/study.json A
bash run_simulated_rr_5folds.sh configs/simulated_rr/study.json B
bash run_simulated_rr_5folds.sh configs/simulated_rr/study.json C
```

Set `PYTHON=/absolute/path/to/python` for the shell launcher if needed. Training
settings accept the existing `ExperimentConfig` options, including CPU/MPS/CUDA,
CNN and scattering model names, subject to the study's fixed radio-only contract.
No alternative training loop is introduced. The script uses five folds; API
`n_folds` can be changed for small studies, launching those folds explicitly.

Experiments share immutable split assignments: A uses tau U(0.1,0.5), eta=1;
B uses tau U(0.1,0.5), eta U(1,4); C disables thresholding and uses eta U(1,4).
`generation` supplies shared physical settings; `experiments.A/B/C` can override
these. Threshold and amplitude accept fixed numbers or ordered two-element
ranges; `threshold: null` disables it. Noise, reference choice, tau and amplitude
have separate deterministic streams, stable across ablations and sample order.

## Splits, labels and provenance

Complete annotations are unioned across cluster aliases using the existing
inventory. Confirmed RR (including RH+RR) are reserved for final evaluation.
Any candidate or unknown annotation is excluded conservatively, including cRH;
DE-only and empty annotations are excluded. RH without RR and NDE are negatives.
The nRR pool is split 80/20, then the 80% is split into five folds through the
existing split utility. All projections/realizations of a halo share a partition.

`halo_identity` supports:

- `snapshot_local`: no cross-snapshot correspondence is claimed; this is a
  limitation when using more than one snapshot.
- `shared_halo_id`: use only after verifying that equal Halo IDs identify the
  same underlying halo in every snapshot.
- `mapping`: provide `halo_groups: {"S072/Halo000": "physical-halo-17", ...}` for
  every selected halo; linked appearances stay together.

`projection_visibility` maps `snapshot/halo/projection` to `visible`, `uncertain`
or `absent`. Uncertain/absent projections are excluded; unannotated projections
are weak positives unless `visible_only: true`. This is **not** a claim that a
3D relic is visible in every projection. Group IDs are retained for future MIL;
MIL training itself is not implemented.

Each fold's reference pool is exactly its real training nRR set. Both simulated
training and validation images draw from this pool. Generation opens no real
validation/test FITS. Split inventory hashes all files for provenance, but this
is not fitting or calibration. The adapter audits group partitions and reference
IDs/paths before expanding the manifest. Unique synthetic sample IDs satisfy the
trainer's one-observation-per-ID interface; the separate halo group ID is used
for leakage checks and aggregate validation metrics.

Outputs include immutable outer/fold JSON, `generation.json`, a JSON manifest,
per-FITS provenance sidecars and FITS in Jy/beam. Hashes cover input HDF5, real
inventory, generated FITS and generation settings. Changed sources/settings
require a new study/output directory; unchanged generated samples are reused.
Incomplete samples are regenerated deterministically. Training creates a new
run per invocation, as in the existing infrastructure.

## Physics and preprocessing assumptions

The supported interpretation is explicitly `log10_erg_s-1_Hz-1_kpc-2`, at emitted
1400 MHz by default. Unsupported units fail rather than being reinterpreted.
Frequency, alpha (default 1.2), Planck18 or a FlatLambdaCDM cosmology with H0/Om0,
threshold, eta, realizations and noise smoothing are configurable. Invalid log
pixels fail explicitly. `pxArea` sets square **physical** pixel size; comoving
`extent`, mass and radius are retained, never mistaken for angular or physical
pixel size. Their mutual consistency with the simulation catalogue is not yet
verified.

Luminosity is converted using `(1+z) Lnu / (4 pi DL²)` and the emitted frequency
`(1+z) nu_obs`. The output TAN grid covers the physical TNG field (`shape * sqrt(pxArea)`),
centered at a synthetic sky coordinate (default RA=0, Dec=0), independent of
LoTSS reference dimensions, position or rotation. If the native angular pixel
scale differs from the reference equal-area scale by at most 5%, native sampling
is preserved exactly. Otherwise, the output dimensions are rounded to the nearest
LoTSS sampling and pixel sizes adjusted to preserve the exact original field
bounds. `pixel_scale_tolerance` and `synthetic_center_deg` are configurable.
Aligned pixel-area overlap conserves integrated Jy/pixel without adding borders
or discarding peripheral pixels. The small-field tangent-plane approximation
remains explicit. Manifests record the output WCS, dimensions, physical/angular
field sizes, native/reference/output scales and convolution edge loss. The unit-sum elliptical beam
uses the existing local celestial WCS Jacobian, including handedness and
rotation; the beam-area factor is applied once. The initial pipeline accepts
equal-area circular FWHM `sqrt(BMAJ*BMIN)` of 4–8 arcsec, including elliptical
beams whose major axis exceeds 8 arcsec, and rejects circular 20 arcsec products.
The actual BMAJ, BMIN and BPA remain unchanged in the convolution and FITS export.

Noise uses Fourier-filtered real Gaussian draws, enforcing Hermitian symmetry
also on even-grid Nyquist modes, with explicit additional smoothing (candidate
sigma=1.5 reference pixels). Its angular width is preserved on the output grid;
`noise_smoothing_sigma_output` records the converted width. The RMS is estimated with the existing outer-background,
sigma-clipped MAD and the final noise is normalized to that RMS using its standard
deviation. Beam-based correlation is an approximation; **sigma=1.5 has not been
calibrated on this dataset**. No uv sampling, interferometric sidelobes or CLEAN
are simulated. Broad diffuse emission can bias the background estimate.

Eta multiplies signal only. FITS export contains no asinh, resizing for CNNs,
geometric augmentation or standardization. Both domains subsequently use full-field area averaging to the CNN size, then
unchanged historical per-image percentile/asinh normalization. The experiment
adapter sets `radio_full_field=True` on real and synthetic samples, including
final evaluation, with a separate processed-cache namespace. Other experiments
retain the historical crop. This is necessary: 500 → 128 historically selects
only a central 256 × 256 window, removing peripheral relics. Generation records
that hypothetical crop's retained signal fraction, and galleries compare the
historical crop against the full-field input actually used. Full-field resizing
preserves peripheral signal but does not establish a common physical scale
across real clusters of different redshifts.
There are no population normalization statistics in this baseline. Nonempty
normalization settings are refused to avoid silently ignored global fitting.
A second radio-noise augmentation is forbidden. Geometry is training-only.

## Validation and final evaluation

Training never evaluates the real test set. Each run writes the existing metrics
and checkpoints plus `simulated_rr_validation.json`, with group-averaged
probabilities (one halo, or one real cluster, per metric contribution), counts,
loss, accuracy, precision, recall, F1, ROC-AUC, PR-AUC (average precision),
confusion matrix and false-positive rate. The decision threshold maximizes
validation group-level F1 on an explicit grid; ties choose the lowest threshold.
Validation performance mixes synthetic RR and real nRR and does not demonstrate
transfer to real relics. Per-image training loss still weights realizations;
aggregation does not implement a multiple-instance learning objective.

After selecting and freezing **one run using development data only**, execute:

```bash
python -m clusterprep.train_simulated_rr --config configs/simulated_rr/study.json \
  --evaluate-final /absolute/path/to/selected/training/run
```

The command reloads the verified best checkpoint and the frozen validation
threshold, evaluates only confirmed real RR and outer-test nRR, and writes
`simulated_rr_final.json` with cluster-level metrics and predictions. It runs
inference on CPU and does not update weights. Do not use final reports to select
folds, ablations, models or thresholds. ROC/PR AUC are null if a class is absent.

```bash
# Development-only comparison, including held-out nRR noise transfer:
python -m clusterprep.simulated_rr_diagnostics --config configs/simulated_rr/study.json --fold 0 --experiment A
# Only after freezing the study, inspect real final-domain diagnostics:
python -m clusterprep.simulated_rr_diagnostics --config configs/simulated_rr/study.json --fold 0 --experiment A --include-final
```

Diagnostics provide RMS, intensity/RMS histograms, masked 2D autocorrelation,
pixel scales, major/minor beams, aperture flux and peak SNR distributions.
Real aperture flux includes source/background emission and is not an isolated
relic flux. Reports never feed calibration. Generation galleries show original
logs, thresholded luminosity, Jy/pixel, beam signal, noise, synthetic image,
reference, and both historical-crop and full-field CNN inputs (one
x/first-realization gallery per halo). A cyan box marks the discarded historical
window; panel titles show actual pixel dimensions. Other projections can be inspected from their manifest FITS. Production FITS retain the simulated halo field. Grid version 2 participates in
the generation fingerprint: old reference-field outputs cannot be resumed as
halo-field outputs. The supplied configuration uses a new output directory,
`results/simulated_rr_halo_field`, preserving previous outputs and the same splits.
For custom configurations, also choose a new output directory before regeneration.

## Reproducible smoke test

```bash
python -m pytest tests/test_simulated_rr.py -q --basetemp=/tmp/clusterprep-rr-smoke
```

Fixtures create tiny HDF5 maps and artificial annotated FITS; no real test images
are consumed. Tests exercise physical conversion, flux conservation/cropping,
beam area, Fourier symmetry, real inverse FFT, RMS/correlation, signal-only
amplitude, split leakage, snapshot grouping, weak-label exclusion, immutable
resumption, ablations, dataset preprocessing, one CPU training epoch, frozen
threshold evaluation and diagnostic galleries. The HDF5 shape override is only
for these miniature fixtures; production defaults to (3,500,500).

No production TNG/LoTSS training, catalogue redshift verification, true luminosity
unit validation or empirical ACF calibration is claimed by these smoke tests.

### Opt-in empirical-background experiment

[empirical.json](empirical.json) adds `generation.noise_model="empirical_psd"`
(default remains `historical`) and `empirical_patch_side=64`. Calibration uses only
fold training references; half the wholly source-masked clean tiles are reserved
for validation. It bypasses extra noise smoothing, not the signal beam.

`cnn_preprocessing.normalization` accepts `historical` or `noise_referenced`
with `lower_sigma=-1`, `upper_sigma=10`. `cnn_preprocessing.fov` accepts
`{"mode":"full_field"}` or
`{"mode":"matched_fov","fov_arcsec":600,"allow_crop":true}`. The fixed extent
must apply to both domains, fit inside all inputs, and pass the synthetic signal
retention audit (`minimum_signal_retained`, default 0.99). 600 arcsec is only a
syntax example. No padding or per-class normalization is performed. Use a new
output directory when changing immutable generation options.

See the [cohort report](../../docs/simulated_rr_validation/empirical_noise_report.md)
for the no-training diagnostic command, results and remaining limitations.

### Opt-in extended-emission SNR amplitude

[extended_snr.json](extended_snr.json) adds `generation.signal_snr` to the empirical
configuration. This mode requires physical `amplitude=1` and empirical PSD noise.
It measures the convolved signal with independent noise draws, then scales only
the signal. Defaults: target 5, filter FWHMs [30, 60, 120] arcsec, 32 noise draws,
`max_multiplier=10`, `limit_policy="reject"`. `flag` caps and records failures;
flagged manifest samples are refused by the training adapter. Omit `signal_snr`
to preserve the physical-amplitude baseline.

Optional top-level `relic_masks` maps full sample IDs to binary FITS masks on the
synthetic output grid, with matching celestial WCS. Config-relative paths and
checksums are supported. Without masks, a documented provisional extended-region
selector is used. See the [pilot report](../../docs/simulated_rr_validation/extended_snr_report.md)
for the estimator, independent validation, limits and diagnostic reproduction.
