"""Training-only empirical 2D background periodograms for the RR study.

Whole source-free tiles avoid the artificial white spectrum produced by filling
masked pixels. Half the accepted tiles are held out from calibration. A trimmed
mean of periodograms is robust to residual outliers; no beam filter is applied.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, binary_dilation, map_coordinates
from scipy.stats import trim_mean
from .radio_noise import background_mask, local_jacobian
from .rr_simulated import checksum, digest, seed_for


def mad(x):
    return float(1.4826022185*np.median(abs(x-np.median(x))))


def periodograms(image, positions, side):
    win = np.outer(np.hanning(side), np.hanning(side))
    return np.array([abs(np.fft.fft2((image[y:y+side, x:x+side]-
                      np.mean(image[y:y+side, x:x+side]))*win))**2/np.sum(win**2)
                     for y, x in positions])


def calibrate(image, wcs, reference_id, reference_info, training_ids, seed=0, side=64):
    if reference_id not in training_ids:
        raise ValueError('Empirical calibration requires a training reference')
    actual_hash = checksum(reference_info['raw_path'])
    if actual_hash != reference_info['hash']:
        raise ValueError('Training reference changed')
    if not isinstance(side, int) or side < 32:
        raise ValueError('Patch side must be an integer >=32')
    bg = background_mask(image)
    median, rms = float(np.median(image[bg])), mad(image[bg])
    residual = np.nan_to_num(image-median)
    smooth = gaussian_filter(residual, 3.)
    smooth_rms = mad(smooth[bg])
    sources = (~np.isfinite(image) | (abs(residual) > 5*rms) |
               (abs(smooth-np.median(smooth[bg])) > 4*smooth_rms))
    sources = binary_dilation(sources, iterations=6)
    positions = [(y, x) for y in range(0, image.shape[0]-side+1, side)
                 for x in range(0, image.shape[1]-side+1, side)
                 if not sources[y:y+side, x:x+side].any()]
    if len(positions) < 16:
        raise ValueError(f'Only {len(positions)} source-free tiles: need >=16, no silent fallback')
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(positions))
    train = [positions[i] for i in order[:len(order)//2]]
    heldout = [positions[i] for i in order[len(order)//2:]]
    power = trim_mean(periodograms(image, train, side), .1, axis=0)
    inverse = np.ix_((-np.arange(side)) % side, (-np.arange(side)) % side)
    power = np.maximum((power+power[inverse])/2, 0)
    values = np.concatenate([image[y:y+side, x:x+side].ravel() for y, x in train])
    provenance = dict(version=1, reference_id=reference_id, reference_sha256=actual_hash,
        training_pool_sha256=digest(sorted(training_ids)), seed=int(seed), patch_side=side,
        calibration_tiles=train, heldout_tiles=heldout, rms=mad(values), median=float(np.median(values)),
        source_mask='abs>5 MAD or Gaussian(sigma=3)>4 smoothed MAD; dilation=6; whole clean tiles',
        estimator='Hann periodograms; 10% trimmed mean; half tiles held out',
        reference_jacobian=local_jacobian(wcs, image.shape).tolist())
    provenance['fingerprint'] = digest(provenance)
    return dict(power=power, provenance=provenance)


_TRANSFORMS = None  # Bounded worker-owned cache; standalone calls remain uncached.


def generate_noise(shape, wcs, calibration, rng):
    """Resample PSD in sky-frequency coordinates, preserving anisotropy/handedness."""
    p = calibration['provenance']; power = calibration['power']; n = len(power)
    out_jac = local_jacobian(wcs, shape)
    import hashlib
    key = ('psd', tuple(shape), p.get('fingerprint'), out_jac.tobytes(),
           np.asarray(p['reference_jacobian']).tobytes(),
           hashlib.sha256(power.tobytes()).digest())
    factor = _TRANSFORMS.get(key) if _TRANSFORMS is not None else None
    if factor is None:
        transform = np.asarray(p['reference_jacobian']).T @ np.linalg.inv(out_jac).T
        singular = np.linalg.svd(transform, compute_uv=False)
        if singular.min() < .5 or singular.max() > 2:
            raise ValueError('Empirical PSD grid supports scale ratios within [0.5, 2] only')
        ky, kx = np.meshgrid(np.fft.fftfreq(shape[0]), np.fft.fftfreq(shape[1]), indexing='ij')
        # Aliased replicas provide correct discrete sampling if output pixels grow.
        mapped = np.zeros(shape)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                coords = transform @ np.stack([kx+dx, ky+dy]).reshape(2, -1)
                valid = np.all((coords >= -.5) & (coords < .5), axis=0)
                interp = map_coordinates(np.fft.fftshift(power),
                    [coords[1]*n+n//2, coords[0]*n+n//2], order=1, mode='grid-wrap')
                mapped += (interp*valid).reshape(shape)
        inverse = np.ix_((-np.arange(shape[0])) % shape[0], (-np.arange(shape[1])) % shape[1])
        mapped = np.maximum((mapped+mapped[inverse])/2, 0)
        factor = np.sqrt(mapped)
        factor.setflags(write=False)
        if _TRANSFORMS is not None:
            _TRANSFORMS.put(key, factor)
    fourier = np.fft.fft2(rng.standard_normal(shape))*factor
    fourier[0, 0] = 0
    field = np.fft.ifft2(fourier)
    if np.max(abs(field.imag)) > 1e-10*max(1., np.max(abs(field.real))):
        raise ValueError('Non-Hermitian empirical noise')
    noise = field.real
    # Match robust RMS (not std) to the source-free calibration tiles.
    scale = mad(noise)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Degenerate empirical PSD')
    return noise*p['rms']/scale


def training_calibration(image, wcs, refid, references, seed, side=64):
    return calibrate(image, wcs, refid, references[refid], references,
                     seed_for(seed, refid, 'empirical_psd'), side)
