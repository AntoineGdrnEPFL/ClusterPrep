"""Independent image-domain observation model; no torch or training transforms.

Assumes log10 spectral surface luminosity in erg/s/Hz/kpc², square physical
pixels given by pxArea, and no uv sampling or CLEAN. Extent is retained as
comoving kpc/h metadata, never used as a physical size without conversion.
"""
from contextlib import nullcontext
import h5py
import numpy as np
from astropy import units as u
from astropy.cosmology import Planck18, FlatLambdaCDM
from astropy.wcs import WCS
from reproject import reproject_exact
from scipy.signal import fftconvolve
from .radio_noise import beam_covariance, _kernel, local_jacobian, estimate_rms

UNITS = 'log10_erg_s-1_Hz-1_kpc-2'
GRID_VERSION = 2


def synthetic_grid(shape, area, redshift, reference_wcs, reference_shape, options):
    """Halo-centered TAN grid; LoTSS contributes sampling, never field bounds."""
    distance = cosmology(options).angular_diameter_distance(redshift).to_value(u.kpc)
    native_scale = float(np.rad2deg(np.sqrt(area) / distance))
    reference_scale = float(np.sqrt(abs(np.linalg.det(local_jacobian(reference_wcs, reference_shape)))))
    tolerance = options.get('pixel_scale_tolerance', .05)
    if not np.isfinite(tolerance) or not 0 <= tolerance <= .5:
        raise ValueError('pixel_scale_tolerance must be between 0 and 0.5')
    native = abs(native_scale / reference_scale - 1) <= tolerance
    output_shape = tuple(shape) if native else tuple(max(2, int(round(n * native_scale / reference_scale))) for n in shape)
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    center = options.get('synthetic_center_deg', [0., 0.])
    if len(center) != 2 or not np.isfinite(center).all() or not -90 < center[1] < 90:
        raise ValueError('Invalid synthetic celestial center')
    wcs.wcs.crval = center
    wcs.wcs.crpix = [(output_shape[1]+1)/2, (output_shape[0]+1)/2]
    # Exact original tangent-plane edge bounds, even after integer rounding.
    wcs.wcs.cdelt = [shape[1]*native_scale/output_shape[1], shape[0]*native_scale/output_shape[0]]
    return wcs, output_shape, dict(grid_version=GRID_VERSION, native_sampling_preserved=native,
        native_pixel_scale_arcsec=native_scale*3600, reference_pixel_scale_arcsec=reference_scale*3600,
        output_shape=list(output_shape), field_of_view_arcsec=[n*native_scale*3600 for n in shape],
        physical_field_kpc=[float(n*np.sqrt(area)) for n in shape],
        synthetic_wcs_header=dict(wcs.to_header()))


def cosmology(options):
    value = options.get('cosmology', {'name': 'Planck18'})
    if value == {'name': 'Planck18'}:
        return Planck18
    if value.get('name') == 'FlatLambdaCDM':
        return FlatLambdaCDM(H0=value['H0'], Om0=value['Om0'])
    raise ValueError('Explicit Planck18 or FlatLambdaCDM cosmology required')


def load_projection(path, halo, projection, expected_shape=(3, 500, 500), *, handle=None):
    if projection not in ('x', 'y', 'z'):
        raise ValueError('Projection must be x, y or z')
    from .paths import resolve_path
    with (h5py.File(resolve_path(path), 'r') if handle is None else nullcontext(handle)) as file:
        group = file[halo]
        if tuple(group['maps'].shape) != tuple(expected_shape):
            raise ValueError(f'Unexpected map shape: {group["maps"].shape}')
        image = np.asarray(group['maps']['xyz'.index(projection)], dtype=np.float64)
        metadata = {k: np.asarray(group.attrs[k]).tolist() for k in ('pxArea', 'extent', 'M_Crit200', 'R_Crit200')}
    if not np.isfinite(image).all():
        raise ValueError('Non-finite log luminosity: encoding must be verified explicitly')
    for key in ('pxArea', 'M_Crit200', 'R_Crit200'):
        if not np.isfinite(metadata[key]) or metadata[key] <= 0:
            raise ValueError(f'Invalid {key}')
    if not np.isfinite(metadata['extent']).all():
        raise ValueError('Invalid comoving extent')
    return image, metadata


def threshold_luminosity(log_map, tau):
    log_map = np.asarray(log_map, dtype=float)
    if not np.isfinite(log_map).all():
        raise ValueError('Non-finite logarithmic luminosity')
    if tau is not None and not 0 <= tau <= 1:
        raise ValueError('tau must be in [0,1] or None')
    lo, hi = np.percentile(log_map, [1, 99])
    cutoff = None if tau is None else float(lo + tau * (hi - lo))
    with np.errstate(over='raise', invalid='raise'):
        linear = np.power(10., log_map)
    if cutoff is not None:
        linear[log_map < cutoff] = 0
    return linear, cutoff


def luminosity_to_flux(linear, area, redshift, options):
    if options.get('luminosity_units', UNITS) != UNITS:
        raise ValueError('Unsupported luminosity interpretation; no silent unit conversion')
    if not np.isfinite(redshift) or redshift <= 0 or not np.isfinite(area) or area <= 0:
        raise ValueError('Positive finite redshift and physical area required')
    nu0, nu = options.get('reference_frequency_mhz', 1400.), options.get('observed_frequency_mhz', 144.)
    alpha = options.get('spectral_index', 1.2)
    if not np.isfinite([nu0, nu, alpha]).all() or min(nu0, nu) <= 0:
        raise ValueError('Invalid spectrum')
    factor = ((1 + redshift) * nu / nu0) ** (-alpha)
    distance = cosmology(options).luminosity_distance(redshift).to_value(u.cm)
    return linear * factor * area * (1 + redshift) * 1e23 / (4 * np.pi * distance**2), float(factor)


def resample_flux(flux, area, redshift, target_wcs, shape, options):
    """Exact spherical polygon overlap of surface brightness, then Jy/pixel.

    TAN pixels approximate constant angular area over this small field; the
    approximation and the measured finite-FOV loss are recorded in provenance.
    Partial edge pixels are multiplied by coverage (no edge renormalization).
    """
    distance = cosmology(options).angular_diameter_distance(redshift).to_value(u.kpc)
    scale = np.rad2deg(np.sqrt(area) / distance)
    center = target_wcs.pixel_to_world((shape[1]-1)/2, (shape[0]-1)/2)
    source = WCS(naxis=2)
    source.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    source.wcs.crval = [center.ra.deg, center.dec.deg]
    source.wcs.crpix = [(flux.shape[1]+1)/2, (flux.shape[0]+1)/2]
    source.wcs.cdelt = [scale, scale]
    target_area = abs(np.linalg.det(local_jacobian(target_wcs, shape)))
    brightness, coverage = reproject_exact((flux / scale**2, source), target_wcs,
                                          shape_out=shape, parallel=False)
    result = np.nan_to_num(brightness) * coverage * target_area
    return result, dict(input_flux_jy=float(flux.sum()), resampled_flux_jy=float(result.sum()),
                        resampling_flux_loss_jy=float(flux.sum()-result.sum()),
                        spatial_assumption='square pxArea physical pixels; local TAN constant-area approximation')


def correlated_noise(shape, covariance, rms, smoothing_sigma, rng):
    """Real white Gaussian FFT times a real even transfer function: Hermitian.

    Filtering real white noise avoids incorrect independent complex draws on
    the self-conjugate FFT axes. Symmetrization also handles even-grid Nyquist
    modes for rotated elliptical covariances.
    """
    if not np.isfinite([rms, smoothing_sigma]).all() or rms <= 0 or smoothing_sigma < 0:
        raise ValueError('Invalid noise RMS or smoothing sigma')
    ky, kx = np.meshgrid(np.fft.fftfreq(shape[0]), np.fft.fftfreq(shape[1]), indexing='ij')
    cov = np.asarray(covariance) + np.eye(2) * smoothing_sigma**2
    power = cov[0, 0]*kx*kx + 2*cov[0, 1]*kx*ky + cov[1, 1]*ky*ky
    filt = np.exp(-2*np.pi**2*power)
    inverse = np.ix_((-np.arange(shape[0])) % shape[0], (-np.arange(shape[1])) % shape[1])
    filt = (filt + filt[inverse]) / 2
    fourier = np.fft.fft2(rng.standard_normal(shape)) * filt
    fourier[0, 0] = 0
    field = np.fft.ifft2(fourier)
    noise = field.real
    scale = noise.std()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Degenerate correlated noise')
    return noise * rms / scale, fourier * rms / scale


def observe(log_map, metadata, redshift, reference, header, wcs, options, tau, eta, rng, calibration=None, snr_seed=None, relic_mask=None):
    if str(header.get('BUNIT', '')).lower().replace(' ', '') not in {'jy/beam', 'jybeam-1'}:
        raise ValueError('LoTSS reference must explicitly be in Jy/beam')
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError('Positive finite amplitude required')
    output_wcs, output_shape, grid_metadata = synthetic_grid(
        log_map.shape, metadata['pxArea'], redshift, wcs, reference.shape, options)
    covariance = beam_covariance(header, output_wcs, output_shape)
    # LoTSS restoring beams are elliptical. The circular FWHM of equal beam
    # area is sqrt(BMAJ*BMIN), not BMAJ. Keep the full covariance for convolution.
    equivalent_beam = float(np.sqrt(header['BMAJ'] * header['BMIN']) * 3600)
    if not 4 <= equivalent_beam <= 8:
        raise ValueError(
            'Initial experiment requires an approximately 6 arcsec equivalent beam '
            f'(4–8 accepted); BMAJ={header["BMAJ"] * 3600:.3f}, '
            f'BMIN={header["BMIN"] * 3600:.3f}, '
            f'sqrt(BMAJ*BMIN)={equivalent_beam:.3f} arcsec')
    linear, cutoff = threshold_luminosity(log_map, tau)
    flux, spectral_factor = luminosity_to_flux(linear, metadata['pxArea'], redshift, options)
    from .field_grid import resize_field
    grid = flux.copy() if output_shape == flux.shape else resize_field(flux, output_shape, flux=True)
    metrics = dict(input_flux_jy=float(flux.sum()), resampled_flux_jy=float(grid.sum()),
                   resampling_flux_loss_jy=float(flux.sum()-grid.sum()), **grid_metadata)
    kernel = _kernel(tuple(covariance.ravel()))
    pixels_per_beam = float(2*np.pi*np.sqrt(np.linalg.det(covariance)))
    convolved = fftconvolve(grid, kernel, mode='same')
    signal = eta * convolved * pixels_per_beam
    sigma = options.get('noise_smoothing_sigma', 1.5)
    output_scale = float(np.sqrt(abs(np.linalg.det(local_jacobian(output_wcs, output_shape))))*3600)
    # Preserve the candidate smoothing's angular scale when sampling changes.
    output_sigma = sigma * grid_metadata['reference_pixel_scale_arcsec'] / output_scale
    noise_model = options.get('noise_model', 'historical')
    if noise_model == 'empirical_psd':
        if calibration is None:
            raise ValueError('Empirical noise requires an authorized training calibration')
        from .empirical_radio_noise import generate_noise
        noise = generate_noise(output_shape, output_wcs, calibration, rng)
        rms = calibration['provenance']['rms']
        metrics['noise_calibration'] = calibration['provenance']
        sigma = output_sigma = 0.
    elif noise_model == 'historical':
        rms = estimate_rms(reference)
        noise, _ = correlated_noise(output_shape, covariance, rms, output_sigma, rng)
    else:
        raise ValueError('Unknown noise_model')
    baseline_signal = signal
    if options.get('signal_snr') is not None:
        if noise_model != 'empirical_psd' or snr_seed is None or eta != 1.:
            raise ValueError('Extended-SNR mode requires empirical noise, an independent snr_seed, and physical eta=1')
        from .rr_signal_snr import measure, amplify
        measurement, region, measured_region = measure(signal, output_wcs, calibration,
            pixels_per_beam, equivalent_beam, options['signal_snr'], snr_seed, relic_mask)
        signal, report = amplify(signal, measurement)
        report['seed'] = int(snr_seed)
        metrics['signal_snr_calibration'] = report
    metrics['noise_model'] = noise_model
    metrics.update(threshold_log=cutoff, spectral_factor=spectral_factor, noise_rms=rms,
                   noise_smoothing_sigma=sigma, pixels_per_beam=pixels_per_beam,
                   noise_smoothing_sigma_output=output_sigma,
                   beam_edge_flux_loss_jy=float(grid.sum()-convolved.sum()),
                   signal_flux_jy=float(signal.sum()/pixels_per_beam),
                   peak_snr=float(signal.max()/rms),
                   pixel_scale=output_scale)
    stages = dict(original=log_map, thresholded=linear, jy_pixel=grid,
                  signal=signal, noise=noise, reference=reference)
    if options.get('signal_snr') is not None:
        stages.update(baseline_signal=baseline_signal, relic_region=region, measured_relic_region=measured_region)
    return signal + noise, metrics, stages
