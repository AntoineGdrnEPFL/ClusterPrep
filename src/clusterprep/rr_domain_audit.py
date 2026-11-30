"""Read-only audit of completed synthetic FITS, including partial generation runs.

No fitting, calibration changes or training. Noise is deterministically recovered
from saved seeds; signal residuals and selected physical reconstructions check it.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from .rr_simulated import read_json, write_json, checksum
from .io import load_celestial_fits
from .preprocessing import preprocess, normalize
from .field_grid import resize_field
from .radio_noise import background_mask, estimate_rms, beam_covariance
from .simulated_rr_physics import correlated_noise, load_projection, observe


def mad(values):
    values = np.asarray(values); values = values[np.isfinite(values)]
    return float(1.4826022185*np.median(np.abs(values-np.median(values))))


def stats(image):
    values = image[np.isfinite(image)].astype(float)
    result = dict(mean=float(values.mean()), median=float(np.median(values)), std=float(values.std()),
                  robust_rms=mad(values), fraction_zero=float(np.mean(values == 0)),
                  fraction_one=float(np.mean(values == 1)))
    result.update({f'p{p}': float(np.percentile(values, p)) for p in (1, 30, 50, 90, 99)})
    try:
        mask = background_mask(image)
        result.update(background_rms=mad(image[mask]), background_fraction=float(mask.mean()),
                      background_median=float(np.median(image[mask])))
    except ValueError:
        result.update(background_rms=None, background_fraction=None, background_median=None)
    return result


def spectra(image, background=False, side=128):
    """2D Welch periodogram, <=64 non-overlapping patches, Hann-windowed.

    Mean-centered patches; missing/source-masked pixels have zero weight.
    Normalization is sum((window*mask)**2).
    PSD units: image_units² per cycles/pixel in each axis. ACF is window-biased;
    identical estimator is used for both domains, not a fitted noise model.
    """
    mask = np.isfinite(image)
    if background:
        mask &= background_mask(image)
    n = min(side, *image.shape)
    positions = [(y, x) for y in range(0, image.shape[0]-n+1, n)
                 for x in range(0, image.shape[1]-n+1, n)]
    positions = [positions[i] for i in np.linspace(0, len(positions)-1, min(64, len(positions)), dtype=int)]
    win = np.outer(np.hanning(n), np.hanning(n))
    powers = []
    for y, x in positions:
        patch = image[y:y+n, x:x+n]; valid = mask[y:y+n, x:x+n]
        if valid.mean() < .25:
            continue
        weight = win*valid
        residual = np.where(valid, patch-np.mean(patch[valid]), 0.)*weight
        powers.append(abs(np.fft.fft2(residual))**2/np.sum(weight**2))
    if not powers:
        raise ValueError('No suitable patches for spectrum')
    power = np.mean(powers, axis=0)
    correlation = np.fft.fftshift(np.fft.ifft2(power).real)
    correlation /= correlation[n//2, n//2]
    curve = (correlation[n//2, n//2:] + correlation[n//2:, n//2])/2
    crossing = np.flatnonzero(curve <= .5)
    half_width = float(crossing[0]) if len(crossing) else float(n/2)
    return np.fft.fftshift(power).astype('float32'), correlation.astype('float32'), half_width


def audit(root, output):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    generation = read_json(root/'generation.json')
    if generation.get('grid_version') != 2:
        raise ValueError('Audit expects halo-field grid version 2')
    records = [read_json(p) for p in sorted((root/'fits').glob('*.json'))
               if p.with_suffix('.fits').exists()]
    # Freeze inventory at invocation; no dependence on eventual completed manifest.
    write_json(output/'inventory.json', dict(fingerprint=generation['fingerprint'],
        samples=[r['sample_id'] for r in records], sample_count=len(records)))
    by_reference = {}
    for r in records:
        if r['fingerprint'] != generation['fingerprint']:
            raise ValueError('Mixed generation fingerprints')
        if r['reference_lotss_id'] not in generation['fold']['reference_pool']:
            raise ValueError('Reference leakage')
        by_reference.setdefault(r['reference_lotss_id'], []).append(r)
    summaries, comparisons = [], []
    focus = {'Halo049', 'Halo058', 'Halo062'}
    spectrum_dir = output/'spectra'; spectrum_dir.mkdir(exist_ok=True)
    def export(key, domain, stage, array, pixel_arcsec, storage):
        summary = dict(id=key, domain=domain, stage=stage, shape_y=array.shape[0],
                       shape_x=array.shape[1], pixel_arcsec=pixel_arcsec, **stats(array))
        for bg in (False, True):
            try:
                power, ac, width = spectra(array, background=bg)
            except ValueError:
                continue
            suffix = '_background' if bg else ''
            storage[stage+'_psd'+suffix] = power
            storage[stage+'_acf'+suffix] = ac
            summary['acf_half_width_pixels'+suffix] = width
            summary['acf_half_width_arcsec'+suffix] = width*pixel_arcsec
        summaries.append(summary)
        return summary
    for index, (refid, samples) in enumerate(sorted(by_reference.items())):
        info = generation['outer']['real_samples'][refid]
        if checksum(info['raw_path']) != info['hash']:
            raise ValueError('Changed reference')
        reference, header, wcs = load_celestial_fits(info['raw_path'])
        scale = samples[0]['reference_pixel_scale_arcsec']
        refstore = {}
        raw_stats = export(refid, 'real_reference', 'raw', reference, scale, refstore)
        reduced = preprocess({**info, 'radio_full_field': True}, 'raw', 128)['raw']
        refnorm = normalize(reduced)
        red_stats = export(refid, 'real_reference', 'reduced_linear', reduced, scale*reference.shape[0]/128, refstore)
        cnn_stats = export(refid, 'real_reference', 'cnn', refnorm, scale*reference.shape[0]/128, refstore)
        np.savez_compressed(spectrum_dir/(refid+'.npz'), **refstore)
        # Assess background stationarity without using validation/test references.
        tile_rms = []
        for tile_y in range(0, reference.shape[0]-255, 256):
            for tile_x in range(0, reference.shape[1]-255, 256):
                try:
                    tile_rms.append(estimate_rms(reference[tile_y:tile_y+256, tile_x:tile_x+256]))
                except ValueError:
                    pass
        for r in samples:
            image, h, swcs = load_celestial_fits(r['output_fits_path'])
            if (any(h[k] != header[k] for k in ('BMAJ', 'BMIN', 'BPA')) or
                    h['BUNIT'].lower() != header['BUNIT'].lower()):
                raise ValueError('Synthetic beam/units differ from reference')
            if checksum(r['output_fits_path']) != r['output_sha256']:
                raise ValueError('Changed synthetic FITS')
            covariance = beam_covariance(h, swcs, image.shape)
            noise, _ = correlated_noise(image.shape, covariance, r['noise_rms'],
                r['noise_smoothing_sigma_output'], np.random.default_rng(r['noise_seed']))
            signal = image-noise
            store = {}
            simraw = export(r['sample_id'], 'synthetic', 'raw', image, r['pixel_scale'], store)
            # Match the Dataset float32 conversion before area averaging.
            small = resize_field(image.astype('float32'), (128, 128)).astype('float32')
            cnn = normalize(small)
            simred = export(r['sample_id'], 'synthetic', 'reduced_linear', small, r['pixel_scale']*image.shape[0]/128, store)
            simcnn = export(r['sample_id'], 'synthetic', 'cnn', cnn, r['pixel_scale']*image.shape[0]/128, store)
            ns = export(r['sample_id'], 'known_noise', 'noise', noise, r['pixel_scale'], store)
            noise_small = resize_field(noise, (128, 128))
            nsmall = export(r['sample_id'], 'known_noise', 'noise_reduced', noise_small, r['pixel_scale']*image.shape[0]/128, store)
            np.savez_compressed(spectrum_dir/(r['sample_id']+'.npz'), **store)
            # Counterfactual: same angular FOV as the synthetic image, centered
            # on the reference. This is diagnostic only, not a changed dataset.
            n = min(int(round(image.shape[0]*r['pixel_scale']/scale)), *reference.shape)
            y, x = (np.array(reference.shape)-n)//2
            matched = reference[y:y+n, x:x+n]
            matched_small = resize_field(matched.astype('float32'), (128, 128)).astype('float32')
            matched_cnn = normalize(matched_small)
            row = dict(sample_id=r['sample_id'], halo=r['halo_id'], reference_id=refid,
                noise_std_over_target=float(noise.std()/r['noise_rms']),
                noise_mad_over_reference=mad(noise)/raw_stats['background_rms'],
                reference_rms_over_saved=raw_stats['background_rms']/r['noise_rms'],
                noise_edge_mad_over_reference=ns['background_rms']/raw_stats['background_rms'],
                reference_tile_rms_p10=float(np.percentile(tile_rms, 10)) if tile_rms else None,
                reference_tile_rms_p90=float(np.percentile(tile_rms, 90)) if tile_rms else None,
                synthetic_factor=image.shape[0]/128, reference_factor=reference.shape[0]/128,
                synthetic_mean=simcnn['mean'], reference_mean=cnn_stats['mean'],
                matched_reference_mean=float(matched_cnn.mean()),
                synthetic_p99_sigma=simred['p99']/simred['background_rms'],
                reference_p99_sigma=red_stats['p99']/red_stats['background_rms'],
                synthetic_noise_reduction=mad(noise_small)/mad(noise),
                real_background_reduction=red_stats['background_rms']/raw_stats['background_rms'],
                matched_real_background_reduction=estimate_rms(matched_small)/estimate_rms(matched),
                signal_peak_snr_before=float(signal.max()/mad(noise)),
                signal_peak_snr_after=float(resize_field(signal,(128,128)).max()/mad(noise_small)),
                negative_signal_fraction=float(np.mean(signal < -max(1e-9, abs(image).max()*2e-7))),
                source_mask_noise_rms=mad(noise[signal < r['noise_rms']]),
                real_beam_major_arcsec=h['BMAJ']*3600, synthetic_pixel_arcsec=r['pixel_scale'],
                reference_pixel_arcsec=scale)
            if r['halo_id'] in focus and r['projection']=='x' and r['realization_id']==0:
                snapshot = next(s for s in generation['outer']['snapshots'] if s['id']==r['snapshot'])
                log, physical = load_projection(snapshot['path'], r['halo_id'], r['projection'])
                rebuilt, _, stages = observe(log, physical, r['redshift'], reference, header, wcs,
                    generation['options'], r['tau'], r['eta'], np.random.default_rng(r['noise_seed']))
                row['reconstruction_max_abs_error'] = float(np.max(abs(image-rebuilt.astype('float32'))))
                row['noise_reconstruction_max_abs_error'] = float(np.max(abs(noise-stages['noise'])))
                focus_plot(output, r, image, reference, cnn, refnorm, matched_cnn, noise_small, signal)
            comparisons.append(row)
        print(f'References {index+1}/{len(by_reference)}; samples {len(comparisons)}/{len(records)}', flush=True)
    for name, rows in [('statistics', summaries), ('comparisons', comparisons)]:
        fields = sorted(set().union(*(r.keys() for r in rows)))
        with (output/(name+'.csv')).open('w') as f:
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    write_json(output/'summary.json', dict(samples=len(records), references=len(by_reference),
        comparison_medians={k: float(np.median([r[k] for r in comparisons if r.get(k) is not None]))
                            for k in comparisons[0] if k not in {'sample_id','halo','reference_id'}},
        exact_reconstructions=[r for r in comparisons if 'reconstruction_max_abs_error' in r]))


def focus_plot(output, row, image, reference, cnn, refcnn, matched, noise_small, signal):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, title, data in zip(axes[0], ['Synthetic CNN','Reference CNN (full field)','Reference CNN (matched FOV)'], [cnn, refcnn, matched]):
        ax.imshow(data, origin='lower', vmin=0, vmax=1, cmap='inferno');ax.set_title(title)
    for arr, label in [(cnn,'synthetic'),(refcnn,'reference'),(matched,'matched reference')]:
        axes[1,0].hist(arr.ravel(), bins=np.linspace(0,1,51), histtype='step', density=True,label=label)
    axes[1,0].legend();axes[1,0].set_title('CNN intensity distribution')
    for arr,label in [(image,'synthetic raw'),(reference,'reference raw')]:
        power, ac, _ = spectra(arr, background=True)
        n=ac.shape[0];axes[1,1].plot(np.arange(16),ac[n//2,n//2:n//2+16],label=label)
        axes[1,2].plot(np.fft.fftshift(np.fft.fftfreq(n)),power[n//2],label=label)
    axes[1,1].legend();axes[1,1].set_title('Masked background ACF (pixels)')
    axes[1,2].set_yscale('log');axes[1,2].set_title('2D PSD central slice (cycles/pixel)')
    fig.suptitle(row['sample_id']);fig.tight_layout();fig.savefig(output/(row['sample_id']+'.png'),dpi=130);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();audit(a.root,a.output)
    if all((Path(a.root)/'fits'/f'S072_Halo{halo}_x_aug000.json').exists()
           for halo in ('049', '058', '062')):
        focus_ablation(a.root, a.output)


def focus_ablation(root, output):
    """Diagnostic counterfactuals only; does not modify production preprocessing."""
    from .dataset import ClusterDataset
    root, output = Path(root), Path(output)
    results = []
    for halo in ('049', '058', '062'):
        r = read_json(root/'fits'/f'S072_Halo{halo}_x_aug000.json')
        synthetic, header, wcs = load_celestial_fits(r['output_fits_path'])
        real, _, _ = load_celestial_fits(r['reference_lotss_path'])
        images = {'synthetic': synthetic, 'reference': real}
        side = min(round(synthetic.shape[0]*r['pixel_scale']/r['reference_pixel_scale_arcsec']), *real.shape)
        y, x = (np.array(real.shape)-side)//2
        images['matched_reference'] = real[y:y+side, x:x+side]
        entry = dict(sample_id=r['sample_id'], stages={})
        covariance = beam_covariance(header, wcs, synthetic.shape)
        entry['noise_controls'] = {}
        for name, cov, sigma in [('current', covariance, r['noise_smoothing_sigma_output']),
                                  ('no_extra_smoothing', covariance, 0.),
                                  ('half_beam_covariance', covariance/2, 0.)]:
            noise, _ = correlated_noise(synthetic.shape, cov, r['noise_rms'], sigma,
                                         np.random.default_rng(r['noise_seed']))
            _, ac, width = spectra(noise, background=True)
            center = ac.shape[0]//2
            entry['noise_controls'][name] = dict(mad_over_target=mad(noise)/r['noise_rms'],
                acf_lag1=float(ac[center, center+1]), acf_lag2=float(ac[center, center+2]),
                acf_half_width_pixels=width)
            if name == 'current':
                signal = synthetic-noise
                ns = resize_field(noise, (128,128)); ss = resize_field(signal,(128,128))
                entry['signal_detectability'] = dict(
                    before_peak_snr=float(signal.max()/mad(noise)), after_peak_snr=float(ss.max()/mad(ns)),
                    before_area_above_3sigma=float(np.mean(signal>3*mad(noise))),
                    after_area_above_3sigma=float(np.mean(ss>3*mad(ns))),
                    before_flux_fraction_above_3sigma=float(signal[signal>3*mad(noise)].sum()/signal.sum()),
                    after_flux_fraction_above_3sigma=float(ss[ss>3*mad(ns)].sum()/ss.sum()))
        for name, image in images.items():
            reduced = resize_field(image.astype('float32'), (128, 128)).astype('float32')
            mask = background_mask(reduced)
            rms = mad(reduced[mask]); median = float(np.median(reduced[mask]))
            # Same fixed background-relative bounds for both domains, no tuning.
            anchored = normalize(reduced, bounds=(median-rms, median+10*rms))
            normalized = normalize(reduced)
            item = dict(native_shape=list(image.shape), reduced_rms=rms,
                        raw=stats(image),
                        normalization_p30=float(np.percentile(reduced,30)),
                        normalization_p99=float(np.percentile(reduced,99)),
                        p99_minus_background_over_rms=float((np.percentile(reduced,99)-median)/rms),
                        cnn=stats(normalized), diagnostic_fixed_sigma_cnn=stats(anchored),
                        median_asinh_argument=float(10*(np.median(reduced)-np.percentile(reduced,30))/(np.percentile(reduced,99)-np.percentile(reduced,30)+1e-6)))
            if name != 'matched_reference':
                path = r['output_fits_path'] if name=='synthetic' else r['reference_lotss_path']
                info = {'sample': dict(cluster_id='sample', raw_path=path, labels=['RR' if name=='synthetic' else 'NDE'], radio_full_field=True)}
                ds = ClusterDataset(info,['sample'],['non_RR','RR'],task='rr_binary',size=128,processed_dir=None,augment=False)
                tensor = ds[0]['raw'].numpy()[0]
                item['actual_dataset_tensor_max_error'] = float(abs(tensor-normalized).max())
                legacy = preprocess(info['sample'] | {'radio_full_field':False},'raw',128)['raw']
                item['legacy_crop_cnn'] = stats(normalize(legacy))
            entry['stages'][name] = item
        results.append(entry)
    write_json(output/'focus_ablations.json',results)
    return results


if __name__=='__main__':
    main()
