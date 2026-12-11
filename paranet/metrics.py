"""Case-level metrics, as computed by v3_metrics() (pipeline/21_engine_inference_metrics.py) and roi_metrics() /
family_frame() (pipeline/30_evaluation_engine.py).

score       peak of the 3×3×3 mean-filtered tumour probability (patient-level PDAC score)
dice_tumor  argmax tumour Dice; tumour outside the automatic ROI is added to the denominator (counted as missed)
detected    a predicted tumour component of ≥ min_lesion_vox voxels overlaps the reference tumour
n_fp        predicted components of ≥ min_lesion_vox voxels that overlap no reference tumour
A failed localisation scores 0 (score 0, Dice 0 for a PDAC case, not detected).
Across seeds: per-case Dice and score are averaged; a case is detected if the majority of seeds detect it.
"""
import numpy as np
from scipy import ndimage as ndi

MIN_LESION_VOX = 30


def _dice(a, b):
    den = int(a.sum()) + int(b.sum())
    return 2 * int((a & b).sum()) / den if den else float('nan')


def pdac_score(prob_tumor):
    """Peak 3×3×3 mean of the tumour probability (zero padding, as torch avg_pool3d with count_include_pad)."""
    p = np.asarray(prob_tumor, np.float32)
    return float(ndi.uniform_filter(p, size=3, mode='constant', cval=0.0).max())


def case_metrics(prob, lab, outside_vox=0.0, min_lesion_vox=MIN_LESION_VOX):
    """prob: (3, Z, Y, X) probabilities (background, pancreas, tumour); lab: (Z, Y, X) 3-class label."""
    prob = np.asarray(prob, np.float32)
    pred = prob.argmax(0)
    target = np.asarray(lab)
    tumor, tumor_pred = target == 2, pred == 2
    cc, _ = ndi.label(tumor_pred)
    sizes = np.bincount(cc.ravel())
    ids = np.flatnonzero(sizes >= min_lesion_vox); ids = ids[ids > 0]
    keep = np.isin(cc, ids)
    hits = set(np.unique(cc[tumor & keep])) - {0}
    m = dict(score=pdac_score(prob[2]),
             dice_tumor=_dice(tumor_pred, tumor) if tumor.any() else float('nan'),
             dice_panc=_dice(pred >= 1, target >= 1),
             detected=bool((keep & tumor).any()) if tumor.any() else float('nan'),
             n_fp=len(set(ids.tolist()) - hits),
             pred_vox=int(keep.sum()))
    if outside_vox > 0:
        m['dice_tumor'] = 2 * int((tumor_pred & tumor).sum()) / (int(tumor_pred.sum()) + int(tumor.sum()) + outside_vox)
        if not tumor.any():
            m['detected'] = False
    return m


def failed_metrics(positive):
    """Metrics of a case whose pancreas was not localised."""
    return dict(score=0.0, dice_tumor=0.0 if positive else float('nan'), dice_panc=float('nan'),
                detected=False if positive else float('nan'), n_fp=0, pred_vox=0)


def combine_seeds(per_seed):
    """per_seed: list of case_metrics dicts of one case (one per seed) → seed-mean Dice and score, majority-vote detection."""
    dice = float(np.nanmean([m['dice_tumor'] for m in per_seed])) if any(np.isfinite(m['dice_tumor']) for m in per_seed) else float('nan')
    det = [float(m['detected']) for m in per_seed if not (isinstance(m['detected'], float) and np.isnan(m['detected']))]
    return dict(dice_tumor=dice, score=float(np.mean([m['score'] for m in per_seed])),
                detected=(np.mean(det) >= .5) if det else float('nan'))
