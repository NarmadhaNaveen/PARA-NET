import numpy as np
from paranet import ra_map


def test_parenchyma_reference_and_clip():
    rng = np.random.default_rng(0)
    img = rng.normal(100, 20, (20, 40, 40)).astype(np.float32)
    ref = np.zeros(img.shape, bool); ref[5:15, 10:30, 10:30] = True
    ra, info = ra_map(img, ref)
    assert info['ref'] == 'parenchyma'
    assert abs(info['ref_median_hu'] - 100) < 2
    assert ra.dtype == np.float32 and ra.min() >= -5 and ra.max() <= 5
    assert abs(float(np.median(ra[ref]))) < 0.05


def test_soft_tissue_fallback_and_sd_floor():
    img = np.full((10, 20, 20), 60, np.float32)
    ra, info = ra_map(img, np.zeros(img.shape, bool))
    assert info['ref'] == 'soft-tissue fallback'
    assert info['ref_sd_hu'] == 10.0          # constant image → SD floor
    assert np.allclose(ra, 0)


def test_all_voxel_fallback():
    img = np.full((10, 20, 20), -900, np.float32)   # no soft tissue
    ra, info = ra_map(img, None)
    assert info['ref_median_hu'] == -900
