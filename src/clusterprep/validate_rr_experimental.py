"""Small paired RR experiment; no optimization or training is performed."""

import argparse
import csv
from pathlib import Path
import numpy as np
from astropy.io import fits
from .rr_simulated import read_json, write_json, checksum, seed_for, audit_fold, digest
from .io import load_celestial_fits
from .simulated_rr_physics import observe, load_projection, correlated_noise
from .radio_noise import beam_covariance
from .empirical_radio_noise import (
    training_calibration,
    generate_noise,
    periodograms,
    mad,
)
from .rr_experimental import reduce_study, normalize_study
from .rr_domain_audit import stats, spectra


def acf(power):
    a = np.fft.fftshift(np.fft.ifft2(power).real)
    return a / a[tuple(s // 2 for s in a.shape)]


def distance(power, reference):
    a, b = acf(power), acf(reference)
    c = len(a) // 2
    region = np.s_[c - 8 : c + 9, c - 8 : c + 9]
    p, q = power / power.sum(), reference / reference.sum()
    return dict(
        acf_2d_rmse=float(np.sqrt(np.mean((a[region] - b[region]) ** 2))),
        acf_horizontal_rmse=float(
            np.sqrt(np.mean((a[c, c : c + 9] - b[c, c : c + 9]) ** 2))
        ),
        acf_vertical_rmse=float(
            np.sqrt(np.mean((a[c : c + 9, c] - b[c : c + 9, c]) ** 2))
        ),
        psd_total_variation=float(abs(p - q).sum() / 2),
        acf_x_lag1=float(a[c, c + 1]),
        acf_y_lag1=float(a[c + 1, c]),
    )


def run(root, output, halos=("Halo000", "Halo058", "Halo062"), realizations=3):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    g = read_json(root / "generation.json")
    audit_fold(g["outer"], g["fold"])
    refs = {k: g["outer"]["real_samples"][k] for k in g["fold"]["reference_pool"]}
    selected = [
        read_json(root / "fits" / f"S072_{h}_x_aug{i:03d}.json")
        for h in halos
        for i in range(realizations)
    ]
    write_json(
        output / "inventory.json",
        dict(
            baseline_fingerprint=g["fingerprint"],
            samples=[r["sample_id"] for r in selected],
            references=[r["reference_lotss_id"] for r in selected],
            normalization=dict(mode="noise_referenced", lower_sigma=-1, upper_sigma=10),
            matched_fov="paired halo FOV for diagnostics only; no class-specific production rule",
            size=128,
            calibration_seed=g["outer"]["seed"],
        ),
        immutable=True,
    )
    tables, comparisons, validations = [], [], []
    for row in selected:
        key = row["sample_id"]
        refid = row["reference_lotss_id"]
        if (
            refid not in refs
            or checksum(row["output_fits_path"]) != row["output_sha256"]
        ):
            raise ValueError("Invalid baseline or non-training reference")
        reference, rh, rw = load_celestial_fits(refs[refid]["raw_path"])
        cal = training_calibration(reference, rw, refid, refs, g["outer"]["seed"])
        p = cal["provenance"]
        side = p["patch_side"]
        write_json(output / (key + "_calibration.json"), p)
        snap = next(s for s in g["outer"]["snapshots"] if s["id"] == row["snapshot"])
        log, physical = load_projection(snap["path"], row["halo_id"], row["projection"])
        if checksum(snap["path"]) != row["source_sha256"]:
            raise ValueError("Simulation source changed")
        original, header, sw = load_celestial_fits(row["output_fits_path"])
        corrected, metrics, stages = observe(
            log,
            physical,
            row["redshift"],
            reference,
            rh,
            rw,
            {**g["options"], "noise_model": "empirical_psd"},
            row["tau"],
            row["eta"],
            np.random.default_rng(row["noise_seed"]),
            calibration=cal,
        )
        signal = stages["signal"]
        newnoise = stages["noise"]
        oldnoise, _ = correlated_noise(
            original.shape,
            beam_covariance(header, sw, original.shape),
            row["noise_rms"],
            row["noise_smoothing_sigma_output"],
            np.random.default_rng(row["noise_seed"]),
        )
        error = float(np.max(abs((signal + oldnoise).astype("float32") - original)))
        if error != 0:
            raise ValueError(f"Baseline reconstruction mismatch {error}")
        header["NOISRMS"] = p["rms"]
        header["NOISMOD"] = "empirical_psd"
        header["CALHASH"] = p["fingerprint"]
        header["NOISEED"] = row["noise_seed"]
        header["CFGHASH"] = digest(
            dict(
                calibration=p["fingerprint"],
                noise_seed=row["noise_seed"],
                baseline_sha256=row["output_sha256"],
            )
        )
        hdu = fits.PrimaryHDU(corrected.astype("float32"), header)
        hdu.add_checksum(when="clusterprep empirical diagnostic v1")
        hdu.writeto(output / (key + ".fits"), overwrite=True)
        write_json(
            output / (key + ".json"),
            dict(
                sample_id=key,
                noise_seed=row["noise_seed"],
                reference=refid,
                baseline_sha256=row["output_sha256"],
                metrics=metrics,
                output_sha256=checksum(output / (key + ".fits")),
            ),
        )
        # Independent clean reference tiles, never used to estimate the PSD or RMS.
        held = np.mean(periodograms(reference, p["heldout_tiles"], side), axis=0)
        coords = [(y, x) for y in range(0, 512, side) for x in range(0, 512, side)]
        # Compare in reference pixel coordinates so rotated/negative WCS axes do
        # not masquerade as an anisotropy discrepancy in the full 2D ACF.
        validation_seed = seed_for(row["noise_seed"], "heldout_validation")
        en = generate_noise((512, 512), rw, cal, np.random.default_rng(validation_seed))
        hn, _ = correlated_noise(
            (512, 512),
            beam_covariance(rh, rw, reference.shape),
            row["noise_rms"],
            g["options"].get("noise_smoothing_sigma", 1.5),
            np.random.default_rng(validation_seed),
        )
        saved = dict(
            calibration_psd=cal["power"], heldout_psd=held, heldout_acf=acf(held)
        )
        for name, noise in [("historical", hn), ("empirical", en)]:
            power = np.mean(periodograms(noise, coords, side), axis=0)
            saved[name + "_validation_psd"] = power
            saved[name + "_validation_acf"] = acf(power)
            validations.append(
                dict(
                    sample=key,
                    reference=refid,
                    mode=name,
                    validation_seed=validation_seed,
                    train_tiles=len(p["calibration_tiles"]),
                    heldout_tiles=len(p["heldout_tiles"]),
                    rms_over_target=mad(noise) / p["rms"],
                    heldout_rms=mad(
                        np.concatenate(
                            [
                                reference[y : y + side, x : x + side].ravel()
                                for y, x in p["heldout_tiles"]
                            ]
                        )
                    ),
                    calibration_rms=p["rms"],
                    **distance(power, held),
                )
            )
        fig, axes = plt.subplots(4, 4, figsize=(16, 14))
        for j, (name, arr) in enumerate(
            [
                ("historical", original),
                ("empirical", corrected),
                ("reference", reference),
            ]
        ):
            rawpower, rawacf, _ = spectra(arr, background=True, side=64)
            saved[name + "_raw_psd"] = rawpower
            saved[name + "_raw_acf"] = rawacf
            tables.append(
                dict(
                    sample=key,
                    reference=refid,
                    domain=name,
                    policy="native",
                    normalization="none",
                    stage="Jy/beam",
                    **stats(arr),
                )
            )
        for i, mode in enumerate(("full_field", "matched_fov")):
            policy = dict(mode=mode)
            if mode == "matched_fov":
                policy.update(fov_arcsec=row["field_of_view_arcsec"], allow_crop=True)
            reduced = []
            for name, arr, wcs in [
                ("historical", original, sw),
                ("empirical", corrected, sw),
                ("reference", reference, rw),
            ]:
                small, _, meta = reduce_study(arr.astype("float32"), wcs, 128, policy)
                reduced.append(small)
                for norm in ("historical", "noise_referenced"):
                    tensor = normalize_study(small, dict(mode=norm))
                    power, a, width = spectra(tensor, side=64)
                    tag = f"{name}_{mode}_{norm}"
                    saved[tag + "_psd"] = power
                    saved[tag + "_acf"] = a
                    bp, ba, _ = spectra(tensor, background=True, side=64)
                    saved[tag + "_background_psd"] = bp
                    saved[tag + "_background_acf"] = ba
                    tables.append(
                        dict(
                            sample=key,
                            reference=refid,
                            domain=name,
                            policy=mode,
                            normalization=norm,
                            stage="CNN",
                            pixel_arcsec=meta["pixel_arcsec"][0],
                            acf_halfwidth_pixels=width,
                            **stats(tensor),
                        )
                    )
                bp, ba, _ = spectra(small, background=True, side=64)
                saved[f"{name}_{mode}_linear_background_psd"] = bp
                saved[f"{name}_{mode}_linear_background_acf"] = ba
                tables.append(
                    dict(
                        sample=key,
                        reference=refid,
                        domain=name,
                        policy=mode,
                        normalization="none",
                        stage="reduced_Jy/beam",
                        pixel_arcsec=meta["pixel_arcsec"][0],
                        **stats(small),
                    )
                )
            ss, _, meta = reduce_study(signal, sw, 128, policy)
            window = tuple(slice(*s) for s in meta["window"])
            retained = float(signal[window].sum() / signal.sum())
            for j, (name, noise) in enumerate(
                [("historical", oldnoise), ("empirical", newnoise)]
            ):
                ns, _, _ = reduce_study(noise, sw, 128, policy)
                power, a, width = spectra(ns, side=64)
                saved[f"{name}_{mode}_noise_psd"] = power
                saved[f"{name}_{mode}_noise_acf"] = a
                for norm in ("historical", "noise_referenced"):
                    st = normalize_study(reduced[j], dict(mode=norm))
                    rt = normalize_study(reduced[2], dict(mode=norm))
                    from scipy.stats import wasserstein_distance

                    comparisons.append(
                        dict(
                            sample=key,
                            reference=refid,
                            noise=name,
                            policy=mode,
                            normalization=norm,
                            mean_gap=abs(float(st.mean() - rt.mean())),
                            histogram_wasserstein=float(
                                wasserstein_distance(st.ravel(), rt.ravel())
                            ),
                            signal_retained=retained,
                            noise_rms_before=mad(noise),
                            noise_rms_after=mad(ns),
                            noise_rms_ratio=mad(ns) / mad(noise),
                            noise_acf_halfwidth_pixels=width,
                            reference_background_rms_ratio=stats(reduced[2])[
                                "background_rms"
                            ]
                            / stats(reference)["background_rms"],
                            reference_effective_pixel_arcsec=(
                                reference.shape[0]
                                * row["reference_pixel_scale_arcsec"]
                                / 128
                                if mode == "full_field"
                                else row["field_of_view_arcsec"][0] / 128
                            ),
                            effective_pixel_arcsec=meta["pixel_arcsec"][0],
                            peak_snr=float(ss.max() / mad(ns)),
                            flux_above_3sigma=float(
                                ss[ss > 3 * mad(ns)].sum() / ss.sum()
                            ),
                        )
                    )
            # Rows 0/1: baseline percentile and corrected sigma CNN inputs at each FOV.
            for j, (title, arr, norm) in enumerate(
                [
                    ("Baseline", reduced[0], "historical"),
                    ("Real baseline", reduced[2], "historical"),
                    ("Corrected", reduced[1], "noise_referenced"),
                    ("Real sigma", reduced[2], "noise_referenced"),
                ]
            ):
                axes[i, j].imshow(
                    normalize_study(arr, dict(mode=norm)),
                    origin="lower",
                    cmap="inferno",
                    vmin=0,
                    vmax=1,
                )
                axes[i, j].set_title(f"{mode}: {title}")
                axes[i, j].set_axis_off()
        c = side // 2
        for name in ("heldout", "historical_validation", "empirical_validation"):
            a = saved[name + "_acf"]
            power = saved[name + "_psd"]
            axes[2, 0].plot(a[c, c : c + 14], label=name)
            axes[2, 1].plot(a[c : c + 14, c], label=name)
            # Marginal PSD curves preserve horizontal/vertical distinctions.
            axes[2, 2].semilogy(
                np.fft.fftshift(power.sum(axis=0) / power.sum()), label=name
            )
        for ax, title in zip(
            axes[2, :3],
            (
                "Horizontal background ACF",
                "Vertical background ACF",
                "Horizontal marginal PSD",
            ),
        ):
            ax.set_title(title)
            ax.legend(fontsize=7)
        axes[2, 3].imshow(
            saved["empirical_validation_acf"] - saved["heldout_acf"],
            vmin=-0.1,
            vmax=0.1,
            cmap="coolwarm",
        )
        axes[2, 3].set_title("Empirical − heldout 2D ACF")
        for name, col in [
            ("heldout", 0),
            ("historical_validation", 1),
            ("empirical_validation", 2),
        ]:
            power = saved[name + "_psd"]
            axes[3, col].imshow(
                np.fft.fftshift(np.log10(np.maximum(power / power.sum(), 1e-12))),
                vmin=-8,
                vmax=-2,
                cmap="viridis",
            )
            axes[3, col].set_title(name + " 2D PSD")
        for name, arr, norm in [
            ("baseline", reduced[0], "historical"),
            ("corrected", reduced[1], "noise_referenced"),
            ("real", reduced[2], "noise_referenced"),
        ]:
            axes[3, 3].hist(
                normalize_study(arr, dict(mode=norm)).ravel(),
                bins=60,
                range=(0, 1),
                density=True,
                histtype="step",
                label=name,
            )
        axes[3, 3].legend()
        axes[3, 3].set_title("Matched-FOV CNN distributions")
        fig.suptitle(key + " / " + refid)
        fig.tight_layout()
        fig.savefig(output / (key + ".png"), dpi=125)
        plt.close(fig)
        fig, ax = plt.subplots(3, 4, figsize=(16, 10))
        for i, name in enumerate(("historical", "empirical", "reference")):
            tag = f"{name}_matched_fov_noise_referenced_background"
            a = saved[tag + "_acf"]
            power = saved[tag + "_psd"]
            ax[i, 0].imshow(a, vmin=-0.1, vmax=1, cmap="coolwarm")
            ax[i, 0].set_title(name + " CNN background 2D ACF")
            ax[i, 1].imshow(
                np.log10(np.maximum(power / power.sum(), 1e-12)),
                vmin=-7,
                vmax=-2,
                cmap="viridis",
            )
            ax[i, 1].set_title("CNN background 2D PSD")
            ax[0, 2].plot(a[32, 32:46], label=name)
            ax[1, 2].plot(a[32:46, 32], label=name)
            arr = [original, corrected, reference][i]
            ax[2, 2].hist(
                arr.ravel() / p["rms"],
                bins=120,
                range=(-5, 15),
                density=True,
                histtype="step",
                label=name,
            )
            ax[i, 3].plot(
                np.fft.fftshift(power).sum(axis=0) / power.sum(), label="horizontal"
            )
            ax[i, 3].plot(
                np.fft.fftshift(power).sum(axis=1) / power.sum(), label="vertical"
            )
            ax[i, 3].set_yscale("log")
            ax[i, 3].set_title(name + " marginal CNN PSD")
            ax[i, 3].legend()
        for axis, title in zip(
            ax[:, 2],
            (
                "CNN horizontal ACF",
                "CNN vertical ACF",
                "Native Jy/beam / calibration RMS",
            ),
        ):
            axis.set_title(title)
            axis.legend()
        fig.suptitle(key + " matched FOV / common sigma rule (source-masked proxy)")
        fig.tight_layout()
        fig.savefig(output / (key + "_cnn_spectra.png"), dpi=125)
        plt.close(fig)
        np.savez_compressed(output / (key + "_spectra.npz"), **saved)
        print(
            key,
            "clean tiles",
            len(p["calibration_tiles"]),
            len(p["heldout_tiles"]),
            flush=True,
        )
    for name, rows in [
        ("statistics", tables),
        ("comparisons", comparisons),
        ("noise_validation", validations),
    ]:
        with (output / (name + ".csv")).open("w") as f:
            writer = csv.DictWriter(
                f, fieldnames=sorted(set().union(*(r.keys() for r in rows)))
            )
            writer.writeheader()
            writer.writerows(rows)
    summary = {}
    for mode in ("historical", "empirical"):
        rr = [r for r in validations if r["mode"] == mode]
        summary[mode] = {
            k: float(np.median([r[k] for r in rr]))
            for k in (
                "acf_2d_rmse",
                "acf_horizontal_rmse",
                "acf_vertical_rmse",
                "psd_total_variation",
                "rms_over_target",
            )
        }
    summary["factorial"] = {}
    for noise in ("historical", "empirical"):
        for policy in ("full_field", "matched_fov"):
            for norm in ("historical", "noise_referenced"):
                rr = [
                    r
                    for r in comparisons
                    if (r["noise"], r["policy"], r["normalization"])
                    == (noise, policy, norm)
                ]
                summary["factorial"][f"{noise}/{policy}/{norm}"] = {
                    k: float(np.median([r[k] for r in rr]))
                    for k in (
                        "mean_gap",
                        "histogram_wasserstein",
                        "noise_rms_ratio",
                        "peak_snr",
                        "signal_retained",
                        "effective_pixel_arcsec",
                        "flux_above_3sigma",
                    )
                }
    summary.update(
        samples=len(selected),
        references=len(set(r["reference_lotss_id"] for r in selected)),
    )
    write_json(output / "summary.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    run(args.baseline, args.output)


if __name__ == "__main__":
    main()
