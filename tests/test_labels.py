import numpy as np
from paranet import LAB7, anatomy_label, merge_classes


def test_anatomy_label_priorities():
    lab3 = np.array([0, 0, 1, 1, 2, 2])
    anat = np.array([2, 3, 5, 6, 5, 2])            # vein, artery, duct, CBD, duct under tumour, vein under tumour
    y = anatomy_label(lab3, anat)
    assert y.tolist() == [LAB7['vein'], LAB7['artery'], LAB7['duct'], LAB7['cbd'], LAB7['tumor'], LAB7['tumor']]


def test_merge_sums_to_one():
    p = np.random.default_rng(0).random((7, 4, 4, 4)); p /= p.sum(0, keepdims=True)
    m = merge_classes(p)
    assert m.shape == (3, 4, 4, 4)
    assert np.allclose(m.sum(0), 1)
    assert np.allclose(m[0], p[0] + p[5] + p[6]) and np.allclose(m[1], p[1] + p[3] + p[4]) and np.allclose(m[2], p[2])
