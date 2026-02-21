"""
Gas Sensor Array Drift Analysis Package

This package provides tools for analyzing gas sensor drift,
including data loading, preprocessing, exploratory analysis,
and machine learning models for drift detection and gas classification.
"""

__version__ = "1.0.0"
__author__ = "AAI-530 Group 7"
__email__ = "contact@example.com"

from .data_loader import read_single_batch, read_all_batches, validate_dataset
from .data_processor import DataProcessor
from .exploratory_analysis import GasSensorEDA
from .models import SensorDriftLSTM, GasClassificationDNN, prepare_classification_labels

__all__ = [
    'read_single_batch',
    'read_all_batches', 
    'validate_dataset',
    'DataProcessor',
    'GasSensorEDA',
    'SensorDriftLSTM',
    'GasClassificationDNN',
    'prepare_classification_labels'
]
