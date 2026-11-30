import numpy as np
from scipy.ndimage import gaussian_filter
from clusterprep.rr_domain_audit import stats, spectra
from clusterprep.preprocessing import normalize


def test_statistics_and_normalized_clipping():
    rng = np.random.default_rng(2)
    image = rng.normal(0, 1e-4, (256, 256))
    result = stats(image)
    assert abs(result['robust_rms']/1e-4 - 1) < .02
    cnn = stats(normalize(image))
    assert abs(cnn['fraction_zero'] - .3) < .001
    assert .008 < cnn['fraction_one'] < .011
    # Bright structures increase per-image P99 and darken unchanged background.
    bright = image.copy(); bright[:10] += .003
    assert np.median(normalize(bright)[10:]) < np.median(normalize(image)[10:])


def test_psd_acf_shapes_and_correlation():
    noise = np.random.default_rng(8).normal(size=(256, 256))
    power, ac, width = spectra(noise)
    smooth = gaussian_filter(noise, 2)
    _, correlated, broad = spectra(smooth)
    assert power.shape == ac.shape == (128, 128)
    assert np.isfinite(power).all() and (power >= 0).all()
    assert ac[64, 64] == 1 and correlated[64, 64] == 1
    assert abs(power.mean()-noise.var()) < .1
    assert broad > width
