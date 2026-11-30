"""Area-overlap resizing on aligned grids covering identical pixel-edge bounds."""
import numpy as np
from scipy.sparse import csr_matrix


def overlap_weights(source, target):
    edges = np.linspace(0., source, target + 1)
    pixels = np.arange(source)
    return csr_matrix(np.maximum(0., np.minimum(edges[1:, None], pixels + 1) -
                                np.maximum(edges[:-1, None], pixels)))


def resize_field(image, shape, *, flux=False):
    """Integrate Jy/pixel or average surface brightness over the complete field."""
    image = np.asarray(image, dtype=float)
    wy, wx = (overlap_weights(n, m) for n, m in zip(image.shape, shape))
    valid = np.isfinite(image)
    total = (wx @ (wy @ np.where(valid, image, 0.)).T).T
    if flux:
        if not valid.all():
            raise ValueError('Flux resampling requires finite pixels')
        return total
    area = (wx @ (wy @ valid.astype(float)).T).T
    return np.divide(total, area, out=np.full(shape, np.nan), where=area > 0)


def resized_wcs(wcs, old_shape, new_shape):
    """Preserve celestial coordinates at pixel edges, including rotated CD/PC."""
    result = wcs.deepcopy()
    scale = np.asarray(old_shape[::-1]) / np.asarray(new_shape[::-1])
    result.wcs.crpix = (wcs.wcs.crpix - .5) / scale + .5
    if result.wcs.has_cd():
        result.wcs.cd = wcs.wcs.cd @ np.diag(scale)
    else:
        result.wcs.pc = wcs.wcs.get_pc() @ np.diag(scale)
    return result
