"""Label definitions: PANORAMA legend, the 7 training classes of PARA-Net and the merge back to 3 classes.

Same rules as label_anat() in pipeline/27_stageD1_anatomy_dataset.py and merge_classes() in pipeline/30_evaluation_engine.py.
"""
import numpy as np

# PANORAMA label legend (DIAGNijmegen/panorama_labels)
PANORAMA = {'background': 0, 'pdac': 1, 'veins': 2, 'arteries': 3, 'pancreas_parenchyma': 4, 'pancreatic_duct': 5, 'common_bile_duct': 6}
ANAT_LABELS = {'duct': 5, 'cbd': 6, 'vein': 2, 'artery': 3}

# 3-class target (Dataset 501, all comparators) and 7-class target (Datasets 502/503, PARA-Net and its ablation)
LAB3 = {'background': 0, 'pancreas': 1, 'tumor': 2}
LAB7 = {'background': 0, 'pancreas': 1, 'tumor': 2, 'duct': 3, 'cbd': 4, 'vein': 5, 'artery': 6}


def anatomy_label(lab3, anat, anat_labels=ANAT_LABELS):
    """Add anatomy classes to a 3-class label.

    Vessels are written only where the 3-class label is background; duct and CBD may overwrite pancreas but never tumour.
    """
    y = np.asarray(lab3).astype(np.uint8).copy()
    a = np.asarray(anat)
    free = y == 0
    y[free & (a == anat_labels['vein'])] = LAB7['vein']
    y[free & (a == anat_labels['artery'])] = LAB7['artery']
    keep = y != LAB7['tumor']
    y[keep & (a == anat_labels['cbd'])] = LAB7['cbd']
    y[keep & (a == anat_labels['duct'])] = LAB7['duct']
    return y


def merge_classes(prob):
    """7-class probabilities (C, ...) → background / pancreas / tumour by summation.

    background = bg + vein + artery · pancreas = pancreas + duct + CBD · tumour = tumour. Works for numpy arrays and torch tensors.
    """
    parts = [prob[0] + prob[5] + prob[6], prob[1] + prob[3] + prob[4], prob[2]]
    if isinstance(prob, np.ndarray):
        return np.stack(parts)
    import torch
    return torch.stack(parts)
