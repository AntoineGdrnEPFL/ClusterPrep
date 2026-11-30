"""Reproducible signal-amplitude pilot: 3 halos x xyz x 4 targets; no training."""

import argparse
import csv
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from .rr_simulated import read_json, write_json, seed_for, audit_fold, checksum
from .io import load_celestial_fits
from .empirical_radio_noise import training_calibration
from .simulated_rr_physics import load_projection, observe
from .rr_signal_snr import measure, amplify, gallery
from .rr_experimental import reduce_study, normalize_study


def run(baseline, output):
    baseline, output = Path(baseline), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    g = read_json(baseline / "generation.json")
    audit_fold(g["outer"], g["fold"])
    refs = {k: g["outer"]["real_samples"][k] for k in g["fold"]["reference_pool"]}
    opts = dict(
        scales_arcsec=[30.0, 60.0, 120.0],
        noise_realizations=32,
        max_multiplier=10.0,
        limit_policy="flag",
    )
    study = dict(
        fov=dict(mode="full_field"),
        normalization=dict(mode="noise_referenced", lower_sigma=-1, upper_sigma=10),
    )
    rows = []
    manifest = []
    failures = []
    fits_checks = []
    for halo in ("Halo000", "Halo058", "Halo062"):
        source = read_json(baseline / "fits" / f"S072_{halo}_x_aug000.json")
        refid = source["reference_lotss_id"]
        if refid not in refs:
            raise ValueError("Non-training reference")
        ref, header, rw = load_celestial_fits(refs[refid]["raw_path"])
        cal = training_calibration(ref, rw, refid, refs, g["outer"]["seed"])
        snap = next(s for s in g["outer"]["snapshots"] if s["id"] == source["snapshot"])
        if checksum(snap["path"]) != source["source_sha256"]:
            raise ValueError("Simulation changed")
        for axis in "xyz":
            key = f"S072_{halo}_{axis}"
            seed = seed_for(g["outer"]["seed"], key, "signal_snr_pilot")
            noise_seed = seed_for(seed, "observation")
            snr_seed = seed_for(seed, "calibration")
            validation_seed = seed_for(seed, "validation")
            log, phys = load_projection(snap["path"], halo, axis)
            original, metrics, stages = observe(
                log,
                phys,
                snap["redshift"],
                ref,
                header,
                rw,
                {**g["options"], "noise_model": "empirical_psd"},
                source["tau"],
                1.0,
                np.random.default_rng(noise_seed),
                calibration=cal,
            )
            signal, noise = stages["signal"], stages["noise"]
            wcs = WCS(metrics["synthetic_wcs_header"])
            try:
                measurement, region, mask = measure(
                    signal,
                    wcs,
                    cal,
                    metrics["pixels_per_beam"],
                    np.sqrt(header["BMAJ"] * header["BMIN"]) * 3600,
                    opts,
                    snr_seed,
                )
                validation, _, _ = measure(
                    signal,
                    wcs,
                    cal,
                    metrics["pixels_per_beam"],
                    np.sqrt(header["BMAJ"] * header["BMIN"]) * 3600,
                    opts,
                    validation_seed,
                    mask=region,
                )
            except ValueError as exc:
                failures.append(dict(sample=key, error=str(exc)))
                print(key, str(exc), flush=True)
                continue
            np.savez_compressed(
                output / (key + "_components.npz"),
                original_signal=signal,
                noise=noise,
                relic_region=region,
                measured_region=mask,
                empirical_psd=cal["power"],
            )
            for target in (3.0, 5.0, 10.0, 15.0):
                calibrated, report = amplify(signal, measurement, target)
                factor = report["amplification_factor"]
                # This uses a second independent noise ensemble, never the fitting ensemble.
                measured_snr = factor * validation["initial_snr"]
                final = calibrated + noise
                reduced, _, audit = reduce_study(calibrated, wcs, 128, study["fov"])
                reduced0, _, _ = reduce_study(signal, wcs, 128, study["fov"])
                morphology_error = float(
                    np.max(abs(calibrated / calibrated.sum() - signal / signal.sum()))
                )
                cnn_morphology_error = float(
                    np.max(abs(reduced / reduced.sum() - reduced0 / reduced0.sum()))
                )
                name = f"{key}_snr{int(target):02d}"
                row = dict(
                    sample=key,
                    halo=halo,
                    projection=axis,
                    reference=refid,
                    target_snr=target,
                    initial_snr=report["initial_snr"],
                    required_multiplier=report["required_multiplier"],
                    amplification_factor=factor,
                    achieved_snr=report["achieved_snr"],
                    validation_snr=measured_snr,
                    validation_over_prediction=measured_snr / report["achieved_snr"],
                    status=report["status"],
                    target_met=report["target_met"],
                    morphology_max_error=morphology_error,
                    cnn_morphology_max_error=cnn_morphology_error,
                    signal_retained=1.0,
                    region_signal_fraction=report["region_signal_fraction"],
                    measured_region_signal_fraction=report[
                        "measured_region_signal_fraction"
                    ],
                    noise_rms=float(noise.std()),
                    noise_mad=cal["provenance"]["rms"],
                    redshift=snap["redshift"],
                    noise_seed=noise_seed,
                    snr_seed=snr_seed,
                    validation_seed=validation_seed,
                    pixel_arcsec=metrics["pixel_scale"],
                )
                h = wcs.to_header()
                for k in ("BMAJ", "BMIN", "BPA"):
                    h[k] = header[k]
                for k, v in dict(
                    BUNIT="Jy/beam",
                    SIMZ=snap["redshift"],
                    NOISRMS=cal["provenance"]["rms"],
                    NOISMOD="empirical_psd",
                    NOISEED=noise_seed,
                    SNRINIT=row["initial_snr"],
                    SNRTARG=target,
                    SNREXT=row["achieved_snr"],
                    SIGMULT=factor,
                    SNRSTAT=row["status"],
                ).items():
                    h[k] = v
                path = output / (name + ".fits")
                hdu = fits.PrimaryHDU(final.astype("float32"), h)
                hdu.add_checksum(when="clusterprep extended SNR pilot v1")
                hdu.writeto(path, overwrite=True)
                stored = fits.getdata(path).astype(float)
                residual = float(
                    np.max(abs((stored - calibrated) - noise))
                    / cal["provenance"]["rms"]
                )
                small, _, _ = reduce_study(
                    stored.astype("float32"), wcs, 128, study["fov"]
                )
                tensor = normalize_study(small, study["normalization"])
                fits_checks.append(
                    dict(
                        sample=key,
                        target=target,
                        rounding_residual_over_rms=residual,
                        cnn_fraction_one=float(np.mean(tensor == 1)),
                    )
                )
                entry = dict(
                    **row,
                    signal_snr_calibration=report,
                    independent_validation=validation,
                    noise_calibration=cal["provenance"],
                    physical_metadata=phys,
                    tau=source["tau"],
                    physical_eta=1.0,
                    source_sha256=source["source_sha256"],
                    output_fits_path=str(path.resolve()),
                    output_sha256=checksum(path),
                    field_of_view_arcsec=metrics["field_of_view_arcsec"],
                    cnn_policy=study,
                )
                manifest.append(entry)
                rows.append(row)
                gallery(
                    signal,
                    calibrated,
                    noise,
                    wcs,
                    mask,
                    report,
                    output / (name + ".png"),
                    study,
                )
            print(
                key,
                "initial",
                measurement["initial_snr"],
                "eta15",
                rows[-1]["required_multiplier"],
                flush=True,
            )
    write_json(
        output / "manifest.json",
        dict(
            version=1,
            baseline_fingerprint=g["fingerprint"],
            options=opts,
            targets=[3, 5, 10, 15],
            samples=manifest,
            failures=failures,
            training_run=False,
        ),
    )
    if rows:
        with (output / "measurements.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = dict(
        samples=len(rows),
        halo_projections=len(rows) // 4,
        failed_regions=failures,
        targets={
            str(target): dict(
                accepted=sum(
                    r["status"] == "accepted" for r in rows if r["target_snr"] == target
                ),
                flagged=sum(
                    r["status"] != "accepted" for r in rows if r["target_snr"] == target
                ),
                median_multiplier=(
                    float(
                        np.median(
                            [
                                r["amplification_factor"]
                                for r in rows
                                if r["target_snr"] == target
                            ]
                        )
                    )
                    if rows
                    else None
                ),
            )
            for target in (3, 5, 10, 15)
        },
    )
    write_json(output / "summary.json", summary)
    write_json(output / "fits_checks.json", fits_checks)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    run(args.baseline, args.output)
