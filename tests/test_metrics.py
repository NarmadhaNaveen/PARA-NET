import numpy as np
from paranet import case_metrics, failed_metrics, combine_seeds


def _prob(pred):
    p = np.zeros((3, *pred.shape), np.float32)
    for c in range(3): p[c][pred == c] = 1
    return p


def test_perfect_prediction():
    lab = np.zeros((10, 10, 10), np.uint8); lab[2:8, 2:8, 2:8] = 1; lab[3:7, 3:7, 3:7] = 2
    m = case_metrics(_prob(lab), lab)
    assert m['dice_tumor'] == 1 and m['detected'] is True and m['n_fp'] == 0 and m['score'] == 1


def test_outside_roi_counts_as_missed():
    lab = np.zeros((10, 10, 10), np.uint8); lab[3:7, 3:7, 3:7] = 2      # 64 voxels
    m = case_metrics(_prob(lab), lab, outside_vox=64)
    assert abs(m['dice_tumor'] - 2 * 64 / (64 + 64 + 64)) < 1e-9


def test_small_component_not_detected():
    lab = np.zeros((10, 10, 10), np.uint8); lab[4:6, 4:6, 4:6] = 2       # 8 voxels < 30
    m = case_metrics(_prob(lab), lab)
    assert m['detected'] is False and m['dice_tumor'] == 1


def test_failed_and_seeds():
    f = failed_metrics(True)
    assert f['score'] == 0 and f['dice_tumor'] == 0 and f['detected'] is False and np.isnan(f['dice_panc'])
    s = [dict(dice_tumor=.2, score=.4, detected=True), dict(dice_tumor=.4, score=.6, detected=False), dict(dice_tumor=.6, score=.8, detected=True)]
    c = combine_seeds(s)
    assert abs(c['dice_tumor'] - .4) < 1e-9 and abs(c['score'] - .6) < 1e-9 and c['detected']
