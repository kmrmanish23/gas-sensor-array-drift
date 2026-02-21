"""
Data Loader Module for Gas Sensor Array Drift Dataset

This module handles loading and parsing of the gas sensor dataset
from batch files in LibSVM format.
"""

import numpy as np
import pandas as pd
from typing import List, Optional
import os


def read_single_batch(file_path: str, batch_id: int, n_features: int = 128) -> pd.DataFrame:
    """
    Reads a single .dat batch file and returns a DataFrame.
    
    Args:
        file_path: Path to the batch file
        batch_id: Identifier for the batch
        n_features: Number of features per sample (default: 128)
        
    Returns:
        DataFrame with gas_class, concentration, batch_id, and feature columns
    """
    records = []

    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # Split label+concentration from features
            label_part, feature_part = line.split(' ', 1)
            gas_class, concentration = label_part.split(';')

            # Initialize feature vector
            features = np.zeros(n_features)

            # Parse libSVM-style features
            for item in feature_part.split():
                idx, val = item.split(':')
                features[int(idx) - 1] = float(val)

            row = {
                'gas_class': int(gas_class),
                'concentration': float(concentration),
                'batch_id': batch_id
            }

            for i in range(n_features):
                row[f'feature_{i+1}'] = features[i]

            records.append(row)

    return pd.DataFrame(records)


def read_all_batches(base_dir: str, num_batches: int = 10) -> pd.DataFrame:
    """
    Reads all batch files and returns a unified DataFrame.
    
    Args:
        base_dir: Directory containing batch files
        num_batches: Number of batch files to read (default: 10)
        
    Returns:
        Combined DataFrame with all batches
    """
    all_batches = []

    for batch_id in range(1, num_batches + 1):
        file_path = os.path.join(base_dir, f'batch{batch_id}.dat')
        
        if not os.path.exists(file_path):
            print(f"Warning: File {file_path} not found. Skipping.")
            continue
            
        print(f"Reading: {file_path}")
        batch_df = read_single_batch(file_path, batch_id)
        all_batches.append(batch_df)

    if not all_batches:
        raise ValueError("No batch files found in the specified directory.")
        
    return pd.concat(all_batches, ignore_index=True)


def validate_dataset(df: pd.DataFrame) -> None:
    """
    Validates the structure and integrity of the dataset.
    
    Args:
        df: DataFrame to validate
        
    Raises:
        ValueError: If validation fails
    """
    required_cols = (
        ['gas_class', 'concentration', 'batch_id'] +
        [f'feature_{i}' for i in range(1, 129)]
    )
    
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")
    
    # Check for missing values
    missing_values = df.isnull().sum()
    if missing_values.any():
        print(f"Warning: Missing values found:\n{missing_values[missing_values > 0]}")
    
    # Check data types
    if not pd.api.types.is_integer_dtype(df['gas_class']):
        raise ValueError("gas_class should be integer type")
    
    if not pd.api.types.is_integer_dtype(df['batch_id']):
        raise ValueError("batch_id should be integer type")
    
    if not pd.api.types.is_numeric_dtype(df['concentration']):
        raise ValueError("concentration should be numeric type")
    
    print("Dataset validation passed successfully.")
