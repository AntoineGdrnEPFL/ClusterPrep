"""Opt-in RR study transforms; historical preprocessing is untouched by default."""
import numpy as np
from .field_grid import resize_field, resized_wcs
from .radio_noise import background_mask, local_jacobian
from .preprocessing import normalize


def normalize_study(image, settings=None):
    settings = settings or {}
    mode = settings.get('mode', 'historical')
    if mode == 'historical':
        return normalize(image)
    if mode != 'noise_referenced' or set(settings) - {'mode', 'lower_sigma', 'upper_sigma'}:
        raise ValueError('Unknown study normalization')
    lower, upper = settings.get('lower_sigma', -1.), settings.get('upper_sigma', 10.)
    if not np.isfinite([lower, upper]).all() or lower >= upper:
        raise ValueError('Finite ordered sigma bounds required')
    values = np.asarray(image)[background_mask(image)].astype(float)
    median = np.median(values)
    rms = 1.4826022185 * np.median(abs(values-median))
    # Dimensionless bounds avoid the historical 1e-6 Jy epsilon changing the
    # sigma rule with angular downsampling. Keep the same alpha=10 asinh.
    scaled = np.clip(((np.asarray(image)-median)/rms-lower)/(upper-lower), 0, 1)
    return np.nan_to_num(np.arcsinh(10*scaled)/np.arcsinh(10)).astype('float32')


def reduce_study(image, wcs, size=128, policy=None):
    """Explicit central angular crop followed by identical area averaging.

    Fixed FOV is shared by all domains. Crops require explicit acknowledgment;
    never pad a smaller observation or silently fall back to another scale.
    Diagnostic paired-FOV comparisons call this with the simulated halo extent.
    """
    policy = policy or {'mode': 'full_field'}
    mode = policy.get('mode', 'full_field')
    if set(policy) - {'mode', 'fov_arcsec', 'allow_crop'}:
        raise ValueError('Unknown FOV policy settings')
    shape = np.array(image.shape)
    scale = np.linalg.norm(local_jacobian(wcs, image.shape), axis=0)[::-1]*3600
    target = shape.copy()
    if mode == 'matched_fov':
        extent = np.broadcast_to(np.asarray(policy['fov_arcsec'], dtype=float), (2,))
        if not np.isfinite(extent).all() or np.min(extent) <= 0:
            raise ValueError('Positive finite angular FOV required')
        target = np.rint(extent/scale).astype(int)
        if np.any(target > shape) or np.any(target < 2):
            raise ValueError('Requested FOV exceeds observed field; no implicit padding')
        if np.any(target < shape) and not policy.get('allow_crop', False):
            raise ValueError('Angular crop requires explicit allow_crop; inspect signal retention')
    elif mode != 'full_field':
        raise ValueError('Unknown FOV mode')
    start = (shape-target)//2
    window = tuple(slice(int(a), int(a+b)) for a, b in zip(start, target))
    cropped = np.asarray(image)[window]
    result = resize_field(cropped, (size, size)).astype('float32')
    meta = dict(window=[[s.start, s.stop] for s in window], original_shape=shape.tolist(),
                cropped_shape=target.tolist(), area_retained=float(np.prod(target)/np.prod(shape)),
                pixel_arcsec=(target*scale/size).tolist(), fov_arcsec=(target*scale).tolist())
    return result, resized_wcs(wcs.slice(window), cropped.shape, result.shape), meta
