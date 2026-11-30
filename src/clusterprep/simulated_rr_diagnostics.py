"""Visual diagnostics; held-out measurements are reports, never calibration inputs."""
from pathlib import Path
import argparse
import numpy as np
from scipy.signal import fftconvolve
from .preprocessing import preprocess, normalize, centered_raw_window
from .radio_noise import background_mask, estimate_rms, local_jacobian
from .io import load_celestial_fits
from .rr_simulated import load_config, read_json, write_json


def acf(image):
    mask = background_mask(image)
    centered = np.where(mask, image - np.median(image[mask]), 0.)
    correlation = fftconvolve(centered, centered[::-1, ::-1], mode='full')
    overlap = fftconvolve(mask.astype(float), mask[::-1, ::-1].astype(float), mode='full')
    correlation /= np.maximum(overlap, 1)
    cy, cx = np.array(image.shape) - 1
    correlation /= correlation[cy, cx]
    radius = min(15, cy, cx)
    return correlation[cy-radius:cy+radius+1, cx-radius:cx+radius+1]


def crop_audit(signal, size):
    ratio = min(signal.shape) // size
    if ratio < 1:
        return dict(historical_crop_available=False, full_field_retained_fraction=1.)
    factor = 1 << (ratio.bit_length() - 1)
    window = centered_raw_window(signal.shape, size, factor)
    total = float(signal.sum())
    return dict(historical_crop_available=True, historical_factor=factor,
                historical_window=[[s.start, s.stop] for s in window],
                historical_signal_retained_fraction=float(signal[window].sum()/total) if total > 0 else None,
                full_field_retained_fraction=1.)


def gallery(stages, synthetic, path, reference_path, output, size=128, study=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    arrays = [(k, stages[k]) for k in ('original', 'thresholded', 'jy_pixel', 'signal', 'noise', 'reference')] + [('synthetic Jy/beam', synthetic)]
    for title, filename in [('synthetic', path), ('reference', reference_path)]:
        for full in (False, True):
            label = f'{title}: ' + (('study policy (used)' if study else 'full field (used)') if full else 'historical crop')
            try:
                info = dict(raw_path=str(filename), cluster_id=title, radio_full_field=full)
                if full and study:
                    info['rr_study'] = study
                processed = preprocess(info, 'raw', size)['raw']
                from .rr_experimental import normalize_study
                arrays.append((label, normalize_study(processed, study.get('normalization')) if full and study else normalize(processed)))
            except ValueError:
                if full:
                    raise
                arrays.append((label + ' unavailable', np.zeros((size, size))))
    from .field_grid import resize_field
    arrays.append(('signal: full field', resize_field(stages['signal'], (size, size))))
    figure, axes = plt.subplots(3, 4, figsize=(17, 12))
    for ax, (title, image) in zip(axes.ravel(), arrays):
        lo, hi = np.nanpercentile(image, [1, 99])
        if hi <= lo:  # Sparse pre-beam signal can occupy <1% of the field.
            lo, hi = np.nanmin(image), np.nanmax(image)
        if title.startswith(('synthetic:', 'reference:')):
            lo, hi = 0., 1.  # CNN comparisons always share one display scale.
        artist = ax.imshow(image, origin='lower', vmin=lo, vmax=hi, cmap='inferno')
        ax.set_title(f'{title}\n{image.shape[1]} × {image.shape[0]} pixels')
        if title == 'synthetic Jy/beam':
            audit = crop_audit(synthetic, size)
            if audit['historical_crop_available']:
                from matplotlib.patches import Rectangle
                (y0, y1), (x0, x1) = audit['historical_window']
                ax.add_patch(Rectangle((x0-.5, y0-.5), x1-x0, y1-y0,
                                      fill=False, edgecolor='cyan', linewidth=1.2))
        figure.colorbar(artist, ax=ax, shrink=.7)
    audit = crop_audit(stages['signal'], size)
    retained = audit.get('historical_signal_retained_fraction')
    figure.suptitle('Halo field preserved; cyan box = historical crop. ' +
                    (f'Historical crop retains {retained:.1%} of beam signal.' if retained is not None else 'Historical crop unavailable.'))
    figure.tight_layout(rect=(0, 0, 1, .96))
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=120)
    plt.close(figure)


def domain_report(config, fold, experiment, include_final=False):
    """Validation nRR assess transfer; final RR/test only with explicit final flag."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = Path(config['output_dir']) / experiment / f'fold_{fold}'
    manifest = read_json(root / 'manifest.json')
    outer = read_json(Path(config['split_dir']) / 'outer_split.json')
    split = read_json(Path(config['split_dir']) / f'fold_{fold}.json')
    sources = [(r['sample_id'], r['output_fits_path'], 'synthetic', r) for r in manifest['samples']]
    for partition in ('train', 'validation', 'test') if include_final else ('train', 'validation'):
        sources.extend((k, outer['real_samples'][k]['raw_path'], f'real_{partition}', {}) for k in split[partition])
    rows, histograms, correlations = [], {}, {}
    bins = np.linspace(-10, 30, 161)
    for key, path, domain, metadata in sources:
        image, header, wcs = load_celestial_fits(path)
        rms = estimate_rms(image)
        pixel_area = abs(np.linalg.det(local_jacobian(wcs, image.shape)))
        beam_area = np.pi * header['BMAJ'] * header['BMIN'] / (4*np.log(2))
        row = dict(sample_id=key, domain=domain, rms=rms, pixel_scale=3600*np.sqrt(pixel_area),
                   beam_major_arcsec=3600*header['BMAJ'], beam_minor_arcsec=3600*header['BMIN'],
                   aperture_flux_jy=float(np.nansum(image)*pixel_area/beam_area),
                   peak_snr=float(np.nanmax(image)/rms), signal_flux_jy=metadata.get('signal_flux_jy'))
        rows.append(row)
        histograms.setdefault(domain, []).append(np.histogram(image[np.isfinite(image)]/rms, bins=bins, density=True)[0])
        correlations.setdefault(domain, []).append(acf(image))
    figure, axes = plt.subplots(2, 3, figsize=(14, 8))
    for domain in histograms:
        subset = [r for r in rows if r['domain'] == domain]
        for ax, field in zip(axes.ravel()[:4], ['rms', 'pixel_scale', 'beam_major_arcsec', 'aperture_flux_jy']):
            ax.hist([r[field] for r in subset], bins=15, alpha=.4, label=domain)
            ax.set_title(field)
        axes[1, 1].plot((bins[:-1]+bins[1:])/2, np.mean(histograms[domain], axis=0), label=domain)
        curve = np.mean(correlations[domain], axis=0)
        axes[1, 2].plot(curve[curve.shape[0]//2], label=domain)
    axes[1, 1].set_title('Intensity / background RMS')
    axes[1, 2].set_title('Masked background ACF central row')
    axes[0, 0].legend(fontsize=7)
    figure.tight_layout()
    suffix = 'final' if include_final else 'development'
    figure.savefig(root / f'domain_{suffix}.png', dpi=120)
    plt.close(figure)
    write_json(root / f'domain_{suffix}.json', dict(samples=rows, calibration='No fit; smoothing is an explicit candidate',
               autocorrelation={k: np.mean(v, axis=0).tolist() for k, v in correlations.items()}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--fold', type=int, required=True)
    p.add_argument('--experiment', choices=['A', 'B', 'C'], default='A')
    p.add_argument('--include-final', action='store_true')
    a = p.parse_args()
    domain_report(load_config(a.config), a.fold, a.experiment, a.include_final)


if __name__ == '__main__':
    main()
