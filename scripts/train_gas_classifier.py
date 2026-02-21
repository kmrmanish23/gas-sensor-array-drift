#!/usr/bin/env python3
"""
Train Gas Classification Model

This script trains a Deep Neural Network for gas classification
using the gas sensor array dataset.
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
from models import GasClassificationDNN, prepare_classification_labels


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description='Train gas classification model')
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
            'dnn': {
                'hidden_layers': [256, 128, 64],
                'dropout': [0.4, 0.3, 0.3],
                'epochs': 30,
                'batch_size': 32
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
    print("TRAINING GAS CLASSIFICATION MODEL")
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
    
    # Prepare classification data
    print("\n4. Preparing classification data...")
    X_train, X_test, y_train, y_test = processor.prepare_classification_data(df_scaled)
    
    # One-hot encode labels
    y_train_cat, num_classes = prepare_classification_labels(y_train)
    y_test_cat, _ = prepare_classification_labels(y_test)
    
    print(f"✓ Classification data prepared:")
    print(f"  - Train: {X_train.shape}")
    print(f"  - Test: {X_test.shape}")
    print(f"  - Classes: {num_classes}")
    
    # Initialize and train DNN model
    print("\n5. Training DNN model...")
    dnn_config = config['models']['dnn']
    
    classifier = GasClassificationDNN(
        input_dim=X_train.shape[1],
        num_classes=num_classes,
        hidden_layers=dnn_config['hidden_layers']
    )
    
    classifier.build_model()
    classifier.summary()
    
    # Train model
    history = classifier.train(
        X_train, y_train_cat,
        validation_split=0.2,
        epochs=dnn_config['epochs'],
        batch_size=dnn_config['batch_size'],
        verbose=1
    )
    
    # Evaluate model
    print("\n6. Evaluating model...")
    test_loss, test_accuracy = classifier.evaluate(X_test, y_test_cat)
    
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    
    # Generate predictions for confusion matrix
    y_pred = classifier.predict_classes(X_test)
    
    # Calculate per-class accuracy
    from sklearn.metrics import classification_report
    class_report = classification_report(y_test, y_pred, output_dict=True)
    
    print("\nPer-class performance:")
    for class_id in sorted(class_report.keys()):
        if class_id.isdigit():
            precision = class_report[class_id]['precision']
            recall = class_report[class_id]['recall']
            f1 = class_report[class_id]['f1-score']
            print(f"  Class {class_id}: P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}")
    
    # Save model and results
    print("\n7. Saving results...")
    
    # Save model
    model_path = os.path.join(args.output_dir, 'gas_classifier.h5')
    classifier.model.save(model_path)
    print(f"✓ Model saved to {model_path}")
    
    # Save scaler
    import joblib
    scaler_path = os.path.join(args.output_dir, 'classifier_scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"✓ Scaler saved to {scaler_path}")
    
    # Save confusion matrix plot
    plot_path = os.path.join(args.plots_dir, 'confusion_matrix.png')
    class_names = [f'Gas {i}' for i in range(1, num_classes + 1)]
    classifier.plot_confusion_matrix(X_test, y_test, class_names=class_names, save_path=plot_path)
    print(f"✓ Confusion matrix saved to {plot_path}")
    
    # Save training history
    history_path = os.path.join(args.output_dir, 'classifier_history.npy')
    np.save(history_path, history)
    print(f"✓ Training history saved to {history_path}")
    
    # Save classification report
    report_path = os.path.join(args.output_dir, 'classification_report.txt')
    with open(report_path, 'w') as f:
        f.write("Gas Classification Report\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Overall Accuracy: {test_accuracy:.4f}\n")
        f.write(f"Overall Loss: {test_loss:.4f}\n\n")
        f.write("Per-class Performance:\n")
        for class_id in sorted(class_report.keys()):
            if class_id.isdigit():
                precision = class_report[class_id]['precision']
                recall = class_report[class_id]['recall']
                f1 = class_report[class_id]['f1-score']
                support = class_report[class_id]['support']
                f.write(f"Class {class_id}: P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}, Support={support}\n")
    
    print(f"✓ Classification report saved to {report_path}")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print(f"Model saved: {model_path}")
    print(f"Plots saved: {args.plots_dir}")
    print(f"Test accuracy: {test_accuracy:.4f}")


if __name__ == "__main__":
    main()
