"""PARA-Net core functions: relative attenuation, label handling and case metrics.

The full training and evaluation pipeline is in pipeline/ (run with scripts/run_pipeline.py or the notebook).
"""
from .ra import ra_map
from .labels import LAB3, LAB7, PANORAMA, anatomy_label, merge_classes
from .metrics import case_metrics, failed_metrics, pdac_score, combine_seeds

__version__ = '1.0.0'
