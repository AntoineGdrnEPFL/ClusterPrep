"""Opt-in signal-only, extended-emission SNR calibration (study version 1).

Provisional regions: 30 arcsec smoothed-signal superlevel enclosing 80% of
positive flux. Components must exceed 8 native AND 2.5 detection-beam areas,
and 4 native AND 2 detection-beam FWHMs in their longest extent.
This rejects isolated beam-sized peaks; it is not a validated relic classifier.
SNR is median filtered signal in a fixed region / filtered empirical noise RMS.
The minimum over declared angular scales is the conservative calibration score.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, label
from .empirical_radio_noise import generate_noise
from .radio_noise import local_jacobian
from .rr_simulated import seed_for, digest

DEFAULTS = dict(target_snr=5., scales_arcsec=[30., 60., 120.], noise_realizations=32,
                max_multiplier=10., limit_policy='reject', region_flux_fraction=.8,
                minimum_beam_areas=8., minimum_extent_beams=4., detection_fwhm_arcsec=30.,
                minimum_detection_beam_areas=2.5, minimum_detection_extent_beams=2.)


def settings(value):
    if not isinstance(value, dict) or set(value)-set(DEFAULTS):
        raise ValueError('Unknown extended-SNR calibration settings')
    result = {**DEFAULTS, **value}
    positive = ['target_snr', 'max_multiplier', 'minimum_beam_areas', 'minimum_extent_beams', 'detection_fwhm_arcsec',
                'minimum_detection_beam_areas', 'minimum_detection_extent_beams']
    if any(not np.isfinite(result[k]) or result[k] <= 0 for k in positive):
        raise ValueError('Positive finite SNR/amplification/region settings required')
    if result['max_multiplier'] < 1 or not 0 < result['region_flux_fraction'] < 1:
        raise ValueError('Invalid multiplier limit or region flux fraction')
    scales = np.asarray(result['scales_arcsec'], dtype=float)
    if scales.ndim != 1 or not len(scales) or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError('Positive angular filter FWHMs required')
    if result['limit_policy'] not in ('reject', 'flag'):
        raise ValueError('limit_policy must be reject or flag')
    if not isinstance(result['noise_realizations'], int) or result['noise_realizations'] < 4:
        raise ValueError('At least four independent empirical noise draws required')
    return result


def relic_region(signal, pixels_per_beam, beam_arcsec, pixel_arcsec, options, mask=None):
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != signal.shape or mask.dtype != bool or not mask.any():
            raise ValueError('Relic mask must be a nonempty boolean mask on the output grid')
        return mask.copy(), 'provided_output_grid_mask'
    positive = np.maximum(signal, 0)
    detection_fwhm = options['detection_fwhm_arcsec']
    positive = gaussian_filter(positive, detection_fwhm/(np.sqrt(8*np.log(2))*pixel_arcsec),
                               mode='constant', truncate=3.)
    effective_fwhm = np.sqrt(beam_arcsec**2+detection_fwhm**2)
    effective_area = np.pi/(4*np.log(2))*(effective_fwhm/pixel_arcsec)**2
    minimum_area = max(options['minimum_beam_areas']*pixels_per_beam,
                       options['minimum_detection_beam_areas']*effective_area)
    minimum_extent = max(options['minimum_extent_beams']*beam_arcsec,
                         options['minimum_detection_extent_beams']*effective_fwhm)
    values = np.sort(positive.ravel())[::-1]
    if not np.isfinite(signal).all() or values.sum() <= 0:
        raise ValueError('No positive finite simulated signal')
    cutoff = values[min(np.searchsorted(np.cumsum(values), options['region_flux_fraction']*values.sum()), len(values)-1)]
    components, count = label(positive >= cutoff)
    mask = np.zeros(signal.shape, dtype=bool)
    for i in range(1, count+1):
        yy, xx = np.where(components == i)
        if (len(yy) >= minimum_area and
            max(np.ptp(yy), np.ptp(xx))*pixel_arcsec >= minimum_extent):
            mask[yy, xx] = True
    if not mask.any():
        raise ValueError('No extended region survives provisional compact-component rejection; provide a relic mask')
    return mask, 'provisional_flux_superlevel_extended_components_v1'


def measure(signal, wcs, calibration, pixels_per_beam, beam_arcsec, options, seed, mask=None):
    """Fixed mask, same Gaussian filtering for signal and independent noise.

    RMS is ensemble sqrt(mean(noise_filtered**2)) inside the fixed region.
    No subtraction of each region's mean: coherent low-frequency noise counts.
    At field edges, normalize the truncated Gaussian by its available weight
    identically for signal and noise. No peripheral relic pixels are discarded.
    """
    opts = settings(options)
    jac = local_jacobian(wcs, signal.shape)
    pixel = float(np.sqrt(abs(np.linalg.det(jac)))*3600)
    if not np.allclose(jac.T@jac, np.eye(2)*(pixel/3600)**2, rtol=.01, atol=1e-15):
        raise ValueError('Extended-SNR Gaussian filters require near-square angular pixels')
    region, kind = relic_region(signal, pixels_per_beam, beam_arcsec, pixel, opts, mask)
    sigmas = np.asarray(opts['scales_arcsec'])/(np.sqrt(8*np.log(2))*pixel)
    margin = int(np.ceil(3*sigmas.max()))
    valid = np.zeros(signal.shape, dtype=bool)
    if min(signal.shape) <= 2*margin:
        raise ValueError('Field too small for requested extended-emission filtering scales')
    valid[margin:-margin, margin:-margin] = True
    measured = region.copy()
    if measured.sum() < pixels_per_beam:
        raise ValueError('Insufficient relic region for SNR measurement')
    weights = [gaussian_filter(np.ones(signal.shape), sigma, mode='constant', truncate=3.) for sigma in sigmas]
    seeds = [seed_for(seed, 'extended_snr', i) for i in range(opts['noise_realizations'])]
    powers = [[] for _ in sigmas]
    signal_levels = [float(np.median((gaussian_filter(signal, sigma, mode='constant', truncate=3.)/weight)[measured])) for sigma,weight in zip(sigmas,weights)]
    for noise_seed in seeds:
        noise = generate_noise(signal.shape, wcs, calibration, np.random.default_rng(noise_seed))
        for j, sigma in enumerate(sigmas):
            filtered = (gaussian_filter(noise, sigma, mode='constant', truncate=3.)/weights[j])[measured]
            powers[j].append(float(np.mean(filtered**2)))
    rms = np.sqrt(np.mean(powers, axis=1))
    scores = np.asarray(signal_levels)/rms
    initial = float(scores.min())
    if not np.isfinite(initial) or initial <= 0:
        raise ValueError('Nonpositive/nonfinite extended-emission SNR')
    rows = [dict(fwhm_arcsec=float(scale), signal_median=float(level), noise_rms=float(r), snr=float(score),
                 noise_draw_rms=np.sqrt(power).tolist(),
                 noise_rms_relative_se=float(np.std(power, ddof=1)/np.mean(power)/np.sqrt(len(power))/2))
            for scale,level,r,score,power in zip(opts['scales_arcsec'],signal_levels,rms,scores,powers)]
    return dict(version=1, initial_snr=initial, scales=rows, noise_seeds=seeds,
        noise_calibration_fingerprint=calibration['provenance']['fingerprint'],
        estimator='minimum over scales of region median filtered signal / ensemble filtered-noise RMS',
        region_kind=kind, region_pixels=int(region.sum()), measured_region_pixels=int(measured.sum()),
        region_mask_sha256=digest(region.astype('uint8').tolist()),
        measured_mask_sha256=digest(measured.astype('uint8').tolist()),
        region_signal_fraction=float(signal[region].sum()/signal.sum()),
        measured_region_signal_fraction=float(signal[measured].sum()/signal.sum()),
        filter_border_pixels=margin, filter_edge_region_fraction=float((region & ~valid).sum()/region.sum()),
        edge_policy='same finite-field weight-normalized Gaussian for signal and noise; retain entire region', options=opts), region, measured


def amplify(signal, measurement, target=None, enforce=True):
    opts = measurement['options']
    target = float(opts['target_snr'] if target is None else target)
    if not np.isfinite(target) or target <= 0:
        raise ValueError('Positive finite target SNR required')
    required = max(1., target/measurement['initial_snr'])
    flagged = required > opts['max_multiplier']
    if flagged and opts['limit_policy'] == 'reject' and enforce:
        raise ValueError(f'Extended SNR needs multiplier {required:.4g}, above limit {opts["max_multiplier"]}')
    # Flag mode caps amplification; it never silently exceeds the configured cap.
    applied = min(required, opts['max_multiplier'])
    report = {**measurement, 'target_snr': target, 'required_multiplier': required,
              'amplification_factor': applied, 'achieved_snr': applied*measurement['initial_snr'],
              'status': 'limit_exceeded' if flagged else 'accepted', 'target_met': applied*measurement['initial_snr'] >= target*(1-1e-12),
              'achieved_snr_by_scale': [applied*r['snr'] for r in measurement['scales']]}
    return signal*applied, report


def load_mask(path, wcs, shape):
    from .io import load_celestial_fits
    data, _, mask_wcs = load_celestial_fits(path)
    if data.shape != tuple(shape) or not np.isfinite(data).all() or not np.isin(data, [0,1]).all():
        raise ValueError('Relic FITS mask must be binary, finite and on the synthetic output grid')
    y,x=np.mgrid[0:shape[0]:complex(0,3),0:shape[1]:complex(0,3)]
    distance = wcs.pixel_to_world(x,y).separation(mask_wcs.pixel_to_world(x,y)).arcsec
    if np.max(distance)>1e-3:
        raise ValueError('Relic mask celestial WCS does not match synthetic grid')
    return data.astype(bool)


def gallery(original, calibrated, noise, wcs, mask, report, path, study=None, size=128):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from pathlib import Path
    from .rr_experimental import reduce_study, normalize_study
    study=study or {}
    final=calibrated+noise
    baseline_small,_,_=reduce_study(original+noise,wcs,size,study.get('fov'))
    small,_,_=reduce_study(final,wcs,size,study.get('fov'))
    norm=study.get('normalization', {'mode':'noise_referenced'})
    fig,axes=plt.subplots(2,3,figsize=(14,9))
    rms=float(np.sqrt(np.mean(noise**2)))
    panels=[('Original signal / noise RMS',original/rms),('Calibrated signal / noise RMS',calibrated/rms),
            ('Unchanged noise / RMS',noise/rms),('Final observation / RMS',final/rms),
            ('Original CNN input',normalize_study(baseline_small,norm)),('Calibrated CNN input',normalize_study(small,norm))]
    for i,(ax,(title,arr)) in enumerate(zip(axes.ravel(),panels)):
        lo,hi=(0,1) if i>=4 else (-1,15)
        im=ax.imshow(arr,origin='lower',cmap='inferno',vmin=lo,vmax=hi)
        if i in (0,1): ax.contour(mask,levels=[.5],colors='cyan',linewidths=.6)
        ax.set_title(title);fig.colorbar(im,ax=ax,shrink=.75)
    fig.suptitle(f"Extended SNR {report['initial_snr']:.3g} → {report['achieved_snr']:.3g}; target {report['target_snr']:g}; "
                 f"signal ×{report['amplification_factor']:.3g}; {report['status']}")
    fig.tight_layout();Path(path).parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=120);plt.close(fig)
