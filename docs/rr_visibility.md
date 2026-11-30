# Radio relic visibility pilot

This opt-in pipeline uses `simulated_rr_physics.observe`, training-only empirical PSD calibration, and the same `reduce_study` / `normalize_study` transforms used by the experimental `ClusterDataset` path. Historical training workflows are unchanged. It writes no synthetic FITS, intermediate image arrays, or noise realizations. The only retained numerical array is a small reusable calibration PSD. Original HDF5 files are opened read-only.

From the project parent directory:

```sh
PYTHONPATH=clusterprep/src .venv/bin/python -m clusterprep.rr_visibility \
  --config clusterprep/configs/simulated_rr/visibility.json \
  --source simulated_RR --output results/rr_visibility_pilot --count 100

PYTHONPATH=clusterprep/src .venv/bin/python -m streamlit run \
  clusterprep/src/clusterprep/rr_visibility_app.py -- \
  --output results/rr_visibility_pilot
```

Install the package's `visibility` optional dependencies if needed. Run one local annotation session at a time. The app loads PNGs and metadata only; each Save decision atomically replaces annotations and regenerates exports. All candidates remain accessible, including zero-scoring candidates. The default queue interleaves four score quantiles, with deterministic random ordering inside each quantile. No keyboard shortcuts are installed.

## Inputs and provenance

The inventory distributes records round-robin across snapshot files after deterministically permuting halo IDs within each snapshot. Each chosen record validates all three maps and required physical attributes; invalid records are logged and replaced. Snapshot-qualified identity is preserved. There is no verified cross-snapshot merger-tree mapping in the current configuration. `group_id` is therefore snapshot-local and `cross_snapshot_identity` is `unknown`. `conservative_split_group` co-groups equal numerical halo IDs across snapshots as a precaution, **not as a verified physical identity**. A future split must either use this conservative group or supply verified `halo_groups` in the configuration; snapshot-local groups alone cannot guarantee absence of cross-snapshot leakage.

Redshifts S050=1, S067=.5, S078=.3, S084=.2, S091=.1, S099=0 were supplied by the user; S072=.4 reuses existing configuration. S099 is explicitly observed at z=.1 per user instruction, while `simulation_redshift=0` remains recorded. `redshift` denotes the observation redshift used for flux and angular size conversion.

The saved fold-0 real training pool is audited before any reference FITS is opened. A deterministic sorted search selects the first reference with a 4–8 arcsec equivalent beam and sufficient clean empirical calibration patches. Only authorized training FITS are examined. Rejected references and reasons are saved. A single reference controls instrumental variation across this pilot. The PSD, its provenance, checksums, seeds, source paths, code hashes, package versions, beam, full WCS, physical attributes, tau, eta, spectral assumptions and preprocessing policy are retained. No target-SNR amplification occurs. The fixed default tau=.3 can be disabled with JSON null; eta defaults to 1.

`config.json` is immutable for an output directory. Rerunning an identical command verifies source and calibration fingerprints and skips completed preview pairs. Changed configuration or code requires a fresh output directory. `--limit 6 --count 7` runs a small smoke test without changing the saved processing identity. It can then resume without the limit. Atomic per-candidate JSON records support recovery if a CSV write is interrupted.

Exact in-memory regeneration:

```python
from clusterprep.rr_visibility import regenerate
original, tensor = regenerate('results/rr_visibility_pilot', 'S050_Halo000_x')
```

Use an actual `sample_id` from `scores.csv`. Regeneration checks source, reference, calibration, provenance, code, dependency and tensor fingerprints. `tensor_sha256` hashes the actual float32 128×128 input; PNGs are display encodings, not training inputs. The observation is cast to float32 at the same boundary as the existing FITS-loading training path before area-overlap reduction. The full halo FOV is retained.

## Ranking heuristic

Scores are not probabilities or astrophysical labels. A provisional flux-superlevel mask enclosing 80% of positive signal is formed after 30 arcsec smoothing, using the existing extended-SNR region selector. Components must meet both native and detection-beam area/extent cuts. Isolated unresolved components fail these cuts, receive score zero, and are flagged uncertain rather than dropped.

For each connected component, measure the median signal after Gaussian filtering at 30, 60, and 120 arcsec FWHM. Divide by ensemble RMS of the identically filtered **independent** empirical noise realizations inside that region. Finite-field weights handle edges identically for signal and noise. The minimum SNR across scales is the conservative extended SNR. Four draws are the pilot default; this is a noisy estimate, configurable upward. Filtered RMS and all draw seeds are retained.

Select the component maximizing `extended_snr * (1-exp(-area_beams/20))`. Its area in native beam units and elongation from unweighted pixel-coordinate covariance define extent and morphology. Elongation is a weak preference, never a required relic shape. Region selection can miss fragmented or diffuse emission; low scores must remain in the human queue.

The CNN metric uses the region projected by area overlap to 128×128 (coverage >=.25), median downsampled signal divided by independent downsampled noise RMS, and positive contrast between the **actual normalized input** and the same-noise-only input normalized by the shared function. This counterfactual is a heuristic and can be affected by normalization saturation/background estimation.

All normalizations use fixed constants, independent of this pilot's score distribution:

- Extended SNR: `1-exp(-max(SNR,0)/5)`.
- Extent: `1-exp(-area_beams/20)`.
- Morphology: `clip((elongation-1)/3,0,1)`.
- CNN: `(1-exp(-max(CNN_SNR,0)/3)) * (1-exp(-contrast/.15)) * min(1,region_pixels/8)`.

The weighted mean (default .4, .2, .1, .3) is multiplied by `sqrt(snr_score * extent_score)` to prevent shape alone from elevating undetectable/compact sources. Low SNR (<3), insufficient native area (<8 beams), or insufficient CNN support (<8 pixels) triggers uncertainty. All other morphology remains provisional until human review. No held-out real RR images are used to set or tune these constants.

Original previews have a common logarithmic color range [20,32]; clipping affects display only. The original map is preserved. CNN previews have a common [0,1] scale, use the inferno colormap, and retain all 128×128 tensor pixels. Both display lower image origin at the bottom.

## Export and validation after annotation

`selected_projections.csv` contains **only** explicit Visible RR decisions, all source/observation/regeneration fields and halo groups. It is a regeneration manifest for a future generator, not an existing FITS manifest: it intentionally has no fabricated `output_fits_path` or assigned training partition. Existing training generation must explicitly consume these selected IDs before augmenting them. Marginal examples require a separate export and never enter the primary manifest automatically.

```sh
PYTHONPATH=clusterprep/src .venv/bin/python -m clusterprep.rr_visibility \
  --output results/rr_visibility_pilot --include-marginal
PYTHONPATH=clusterprep/src .venv/bin/python -m clusterprep.rr_visibility \
  --output results/rr_visibility_pilot --evaluate
```

Evaluation refuses to run with no annotations. Afterwards it writes category score distributions, reviewed-only precision@k, threshold recall of manually visible projections, snapshot/projection means, Spearman component associations, and a report linking representative low-scoring visible and high-scoring not-visible previews. It never treats unannotated projections as negatives. Until all candidates are reviewed, selection bias limits these metrics; marginal and uncertain decisions are not astrophysical negatives.

## Additional review rounds

Use the round launcher to select another balanced sample while excluding every
snapshot-qualified halo record listed in earlier inventories. It freezes the
new inventory before processing and records the excluded inventory paths and
checksums. Existing observations, calibration policy and scores are reused;
previous output directories and annotations are not changed.

```sh
PYTHONPATH=clusterprep/src .venv/bin/python -m clusterprep.rr_visibility_round \
  --config clusterprep/configs/simulated_rr/visibility.json \
  --source simulated_RR --output results/rr_visibility_round2 \
  --exclude-inventory results/rr_visibility_pilot/inventory.csv --count 100

PYTHONPATH=clusterprep/src .venv/bin/python -m streamlit run \
  clusterprep/src/clusterprep/rr_visibility_app.py --server.address 127.0.0.1 --server.port 8504 -- \
  --output results/rr_visibility_round2
```

Repeat `--exclude-inventory` for each previous round when creating a later one.
Rerun the identical round command to resume; changes to its source config,
excluded inventory, selection code or frozen inventory are rejected. The saved
`round_selection.json` records the selection policy, explicit exclusion keys,
and inventory fingerprint. Different snapshot records with the same numerical
halo ID remain distinct; physical cross-snapshot identity is still unverified.
