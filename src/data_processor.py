"""
Data Processing Module for Gas Sensor Array Drift Dataset

This module handles data cleaning, preprocessing, feature scaling,
and temporal aggregation for time-series analysis.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from typing import List, Tuple, Dict, Any


class DataProcessor:
    """
    Handles data processing operations including cleaning, scaling,
    and temporal aggregation for sensor drift analysis.
    """
    
    def __init__(self):
        self.scaler = None
        self.feature_cols = [f'feature_{i}' for i in range(1, 129)]
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Performs data cleaning operations.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        print("Starting data cleaning...")
        
        # Remove duplicates
        before_count = df.shape[0]
        df_cleaned = df.drop_duplicates()
        after_count = df_cleaned.shape[0]
        
        print(f"Duplicates removed: {before_count - after_count}")
        
        # Enforce data types
        df_cleaned['gas_class'] = df_cleaned['gas_class'].astype(int)
        df_cleaned['batch_id'] = df_cleaned['batch_id'].astype(int)
        df_cleaned['concentration'] = df_cleaned['concentration'].astype(float)
        
        # Ensure feature columns are numeric
        df_cleaned[self.feature_cols] = df_cleaned[self.feature_cols].apply(pd.to_numeric)
        
        print("Data cleaning completed.")
        return df_cleaned
    
    def scale_features(self, df: pd.DataFrame, train_batches: List[int]) -> Tuple[pd.DataFrame, StandardScaler]:
        """
        Scales sensor features using statistics from training batches only.
        
        Args:
            df: Input DataFrame
            train_batches: List of batch IDs to use for scaling statistics
            
        Returns:
            Tuple of (scaled DataFrame, fitted scaler)
        """
        print("Scaling features...")
        
        train_df = df[df['batch_id'].isin(train_batches)]
        
        scaler = StandardScaler()
        scaler.fit(train_df[self.feature_cols])
        
        df_scaled = df.copy()
        df_scaled[self.feature_cols] = scaler.transform(df[self.feature_cols])
        
        self.scaler = scaler
        print("Feature scaling completed.")
        
        return df_scaled, scaler
    
    def batch_aware_split(self, df: pd.DataFrame, train_batches: List[int], 
                         val_batches: List[int], test_batches: List[int]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Splits dataset into train, validation, and test sets based on batch_id.
        
        Args:
            df: Input DataFrame
            train_batches: List of training batch IDs
            val_batches: List of validation batch IDs
            test_batches: List of test batch IDs
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        print("Performing batch-aware data split...")
        
        train_df = df[df['batch_id'].isin(train_batches)]
        val_df = df[df['batch_id'].isin(val_batches)]
        test_df = df[df['batch_id'].isin(test_batches)]
        
        print(f"Train samples: {len(train_df)}")
        print(f"Validation samples: {len(val_df)}")
        print(f"Test samples: {len(test_df)}")
        
        return train_df, val_df, test_df
    
    def aggregate_by_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregates sensor features by batch to create time-series data.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Aggregated DataFrame with mean and std statistics per batch
        """
        print("Aggregating data by batch...")
        
        agg_df = df.groupby('batch_id')[self.feature_cols].agg(['mean', 'std'])
        
        # Flatten column names
        agg_df.columns = [
            f"{col}_{stat}" for col, stat in agg_df.columns
        ]
        
        agg_df.reset_index(inplace=True)
        agg_df = agg_df.sort_values('batch_id').reset_index(drop=True)
        
        print(f"Aggregated data shape: {agg_df.shape}")
        return agg_df
    
    def create_sequences(self, data: np.ndarray, window_size: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Converts time-series data into overlapping sequences for LSTM training.
        
        Args:
            data: Time-ordered feature matrix
            window_size: Number of past batches to use as input
            
        Returns:
            Tuple of (X_sequences, y_sequences)
        """
        print(f"Creating sequences with window size {window_size}...")
        
        X_seq, y_seq = [], []
        
        for i in range(len(data) - window_size):
            X_seq.append(data[i:i + window_size])
            y_seq.append(data[i + window_size])
        
        X_seq = np.array(X_seq)
        y_seq = np.array(y_seq)
        
        print(f"Sequence shapes - X: {X_seq.shape}, y: {y_seq.shape}")
        return X_seq, y_seq
    
    def prepare_classification_data(self, df: pd.DataFrame, test_size: float = 0.2, 
                                   random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepares data for gas classification task.
        
        Args:
            df: Input DataFrame
            test_size: Proportion of data for testing
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        from sklearn.model_selection import train_test_split
        
        print("Preparing classification data...")
        
        X = df[self.feature_cols].values
        y = df['gas_class'].values
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )
        
        print(f"Classification data - Train: {X_train.shape}, Test: {X_test.shape}")
        return X_train, X_test, y_train, y_test
