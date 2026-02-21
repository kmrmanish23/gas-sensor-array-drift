#!/usr/bin/env python3
"""
Train Sensor Drift Detection Model

This script trains an LSTM model for detecting sensor drift
using time-series data from the gas sensor array dataset.
"""

import os
import sys
import argparse
import yaml
import numpy as np
import pandas as pd
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from data_loader import read_all_batches, validate_dataset
from data_processor import DataProcessor
from models import SensorDriftLSTM


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description='Train sensor drift detection model')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--data_dir', type=str, default='data/raw',
                       help='Directory containing batch files')
    parser.add_argument('--output_dir', type=str, default='models',
                       help='Directory to save trained models')
    parser.add_argument('--plots_dir', type=str, default='plots',
                       help='Directory to save plots')
    
    args = parser.parse_args()
    
    # Create directories
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.plots_dir, exist_ok=True)
    
    # Load configuration
    config = load_config(args.config) if os.path.exists(args.config) else {}
    
    # Default configuration
    default_config = {
        'data': {
            'n_features': 128,
            'train_batches': [1, 2, 3, 4, 5, 6],
            'val_batches': [7, 8],
            'test_batches': [9, 10]
        },
        'models': {
            'lstm': {
                'units': 64,
                'dropout': 0.3,
                'epochs': 40,
                'batch_size': 16,
                'window_size': 5
            }
        }
    }
    
    # Merge with loaded config
    for key in default_config:
        if key not in config:
            config[key] = default_config[key]
        else:
            for subkey in default_config[key]:
                if subkey not in config[key]:
                    config[key][subkey] = default_config[key][subkey]
    
    print("=" * 60)
    print("TRAINING SENSOR DRIFT DETECTION MODEL")
    print("=" * 60)
    
    # Load data
    print("\n1. Loading data...")
    try:
        df = read_all_batches(args.data_dir)
        validate_dataset(df)
        print(f"✓ Data loaded successfully: {df.shape}")
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return
    
    # Initialize data processor
    processor = DataProcessor()
    
    # Clean data
    print("\n2. Cleaning data...")
    df_clean = processor.clean_data(df)
    print(f"✓ Data cleaned: {df_clean.shape}")
    
    # Scale features
    print("\n3. Scaling features...")
    train_batches = config['data']['train_batches']
    df_scaled, scaler = processor.scale_features(df_clean, train_batches)
    print("✓ Features scaled")
    
    # Aggregate by batch for time-series analysis
    print("\n4. Aggregating data by batch...")
    agg_df = processor.aggregate_by_batch(df_scaled)
    print(f"✓ Data aggregated: {agg_df.shape}")
    
    # Create sequences for LSTM
    print("\n5. Creating sequences...")
    X_ts = agg_df.drop(columns=['batch_id']).values
    window_size = config['models']['lstm']['window_size']
    X_seq, y_seq = processor.create_sequences(X_ts, window_size)
    
    # Time-aware train-test split
    split_index = int(0.8 * len(X_seq))
    X_train, X_test = X_seq[:split_index], X_seq[split_index:]
    y_train, y_test = y_seq[:split_index], y_seq[split_index:]
    
    print(f"✓ Sequences created - Train: {X_train.shape}, Test: {X_test.shape}")
    
    # Initialize and train LSTM model
    print("\n6. Training LSTM model...")
    lstm_config = config['models']['lstm']
    
    drift_model = SensorDriftLSTM(
        input_shape=(X_train.shape[1], X_train.shape[2]),
        units=lstm_config['units']
    )
    
    drift_model.build_model()
    drift_model.summary()
    
    # Train model
    history = drift_model.train(
        X_train, y_train,
        validation_split=0.2,
        epochs=lstm_config['epochs'],
        batch_size=lstm_config['batch_size'],
        verbose=1
    )
    
    # Evaluate model
    print("\n7. Evaluating model...")
    reconstruction_error = drift_model.evaluate_drift(X_test, y_test)
    
    print(f"Mean Drift Error: {reconstruction_error.mean():.4f}")
    print(f"Std Drift Error: {reconstruction_error.std():.4f}")
    
    # Save model and results
    print("\n8. Saving results...")
    
    # Save model
    model_path = os.path.join(args.output_dir, 'drift_detector.h5')
    drift_model.model.save(model_path)
    print(f"✓ Model saved to {model_path}")
    
    # Save scaler
    import joblib
    scaler_path = os.path.join(args.output_dir, 'drift_scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"✓ Scaler saved to {scaler_path}")
    
    # Save reconstruction error
    error_path = os.path.join(args.output_dir, 'reconstruction_error.npy')
    np.save(error_path, reconstruction_error)
    print(f"✓ Reconstruction error saved to {error_path}")
    
    # Plot drift error
    plot_path = os.path.join(args.plots_dir, 'drift_error.png')
    drift_model.plot_drift_error(reconstruction_error, save_path=plot_path)
    print(f"✓ Drift error plot saved to {plot_path}")
    
    # Save training history
    history_path = os.path.join(args.output_dir, 'training_history.npy')
    np.save(history_path, history)
    print(f"✓ Training history saved to {history_path}")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print(f"Model saved: {model_path}")
    print(f"Plots saved: {args.plots_dir}")
    print(f"Mean drift error: {reconstruction_error.mean():.4f}")


if __name__ == "__main__":
    main()
