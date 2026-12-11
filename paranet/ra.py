"""Parenchyma-relative attenuation (RA).

Each voxel's HU is expressed as a z-score against the patient's own pancreatic parenchyma:
    RA = clip((HU - median_ref) / max(IQR_ref / 1.349, min_sd), -clip, +clip)
Reference: the parenchyma mask (annotation during training, nnU-Net 501 prediction at inference).
If it has fewer than min_vox voxels, soft tissue in the ROI (-100 < HU < 300) is used; if that is also too small, every ROI voxel.
Same computation as ra_map() in pipeline/23_setup.py.
"""
import numpy as np

RA_CLIP, RA_MIN_SD, RA_MIN_VOX = 5.0, 10.0, 200


def ra_map(img, ref_mask, clip=RA_CLIP, min_sd=RA_MIN_SD, min_vox=RA_MIN_VOX):
    """Return (RA volume float32, info dict with ref_median_hu, ref_sd_hu, ref)."""
    hu = np.asarray(img, np.float32)
    ref = np.asarray(ref_mask, bool) if ref_mask is not None else np.zeros(hu.shape, bool)
    used = 'parenchyma' if ref.sum() >= min_vox else 'soft-tissue fallback'
    v = hu[ref] if used == 'parenchyma' else hu[(hu > -100) & (hu < 300)]
    if v.size < min_vox:
        v = hu.ravel()
    med = float(np.median(v))
    q1, q3 = np.percentile(v, [25, 75])
    sd = max(float(q3 - q1) / 1.349, min_sd)
    ra = np.clip((hu - med) / sd, -clip, clip).astype(np.float32)
    return ra, dict(ref_median_hu=med, ref_sd_hu=sd, ref=used)
