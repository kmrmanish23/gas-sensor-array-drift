#!/usr/bin/env python3
"""
Run Full Analysis Pipeline

This script executes the complete gas sensor array drift analysis pipeline:
1. Data loading and validation
2. Exploratory data analysis
3. Data processing and preprocessing
4. Model training (drift detection and gas classification)
5. Evaluation and visualization
"""

import os
import sys
import argparse
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
import time

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from data_loader import read_all_batches, validate_dataset
from data_processor import DataProcessor
from exploratory_analysis import GasSensorEDA
from models import SensorDriftLSTM, GasClassificationDNN, prepare_classification_labels


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description='Run full analysis pipeline')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--data_dir', type=str, default='data/raw',
                       help='Directory containing batch files')
    parser.add_argument('--output_dir', type=str, default='results',
                       help='Directory to save all results')
    parser.add_argument('--skip_eda', action='store_true',
                       help='Skip exploratory data analysis')
    parser.add_argument('--skip_drift', action='store_true',
                       help='Skip drift detection model training')
    parser.add_argument('--skip_classification', action='store_true',
                       help='Skip gas classification model training')
    
    args = parser.parse_args()
    
    # Create output directories
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'models'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'plots'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'eda'), exist_ok=True)
    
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
            },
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
    
    start_time = time.time()
    
    print("=" * 80)
    print("GAS SENSOR ARRAY DRIFT ANALYSIS - FULL PIPELINE")
    print("=" * 80)
    print(f"Output directory: {args.output_dir}")
    print(f"Data directory: {args.data_dir}")
    print(f"Configuration: {args.config}")
    print("=" * 80)
    
    # Step 1: Data Loading
    print("\n📊 STEP 1: DATA LOADING AND VALIDATION")
    print("-" * 50)
    
    try:
        df = read_all_batches(args.data_dir)
        validate_dataset(df)
        print(f"✓ Data loaded successfully: {df.shape}")
        print(f"  - Gas classes: {sorted(df['gas_class'].unique())}")
        print(f"  - Batches: {sorted(df['batch_id'].unique())}")
        print(f"  - Concentration range: {df['concentration'].min():.1f} - {df['concentration'].max():.1f} ppmv")
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return
    
    # Step 2: Exploratory Data Analysis
    if not args.skip_eda:
        print("\n📈 STEP 2: EXPLORATORY DATA ANALYSIS")
        print("-" * 50)
        
        eda = GasSensorEDA(df)
        eda_dir = os.path.join(args.output_dir, 'eda')
        
        # Generate comprehensive EDA report
        eda.generate_eda_report(eda_dir)
        
        # Analyze drift patterns
        drift_patterns = eda.analyze_drift_patterns()
        
        # Save drift analysis
        drift_path = os.path.join(args.output_dir, 'drift_analysis.txt')
        with open(drift_path, 'w') as f:
            f.write("SENSOR DRIFT ANALYSIS\n")
            f.write("=" * 40 + "\n\n")
            f.write("Feature Drift Trends (first 10 features):\n")
            for feature, trend in drift_patterns['feature_drift_trends'].items():
                f.write(f"  {feature}: {trend:.6f}\n")
            
            f.write("\nClass Distribution Drift:\n")
            for class_name, stats in drift_patterns['class_distribution_drift'].items():
                f.write(f"  {class_name}:\n")
                f.write(f"    Mean proportion: {stats['mean_proportion']:.3f}\n")
                f.write(f"    Std proportion: {stats['std_proportion']:.3f}\n")
                f.write(f"    Trend: {stats['trend']:.6f}\n")
        
        print(f"✓ EDA completed and saved to {eda_dir}")
        print(f"✓ Drift analysis saved to {drift_path}")
    else:
        print("\n📈 STEP 2: EXPLORATORY DATA ANALYSIS (SKIPPED)")
    
    # Initialize data processor
    processor = DataProcessor()
    
    # Step 3: Data Processing
    print("\n🔧 STEP 3: DATA PROCESSING")
    print("-" * 50)
    
    # Clean data
    df_clean = processor.clean_data(df)
    print(f"✓ Data cleaned: {df_clean.shape}")
    
    # Scale features
    train_batches = config['data']['train_batches']
    df_scaled, scaler = processor.scale_features(df_clean, train_batches)
    print("✓ Features scaled")
    
    # Save scaler
    import joblib
    scaler_path = os.path.join(args.output_dir, 'models', 'scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"✓ Scaler saved to {scaler_path}")
    
    # Save processed data
    processed_path = os.path.join(args.output_dir, 'processed_data.csv')
    df_scaled.to_csv(processed_path, index=False)
    print(f"✓ Processed data saved to {processed_path}")
    
    # Step 4: Drift Detection Model Training
    if not args.skip_drift:
        print("\n🧠 STEP 4: SENSOR DRIFT DETECTION (LSTM)")
        print("-" * 50)
        
        # Aggregate by batch for time-series analysis
        agg_df = processor.aggregate_by_batch(df_scaled)
        
        # Create sequences for LSTM
        X_ts = agg_df.drop(columns=['batch_id']).values
        window_size = config['models']['lstm']['window_size']
        X_seq, y_seq = processor.create_sequences(X_ts, window_size)
        
        # Time-aware train-test split
        split_index = int(0.8 * len(X_seq))
        X_train, X_test = X_seq[:split_index], X_seq[split_index:]
        y_train, y_test = y_seq[:split_index], y_seq[split_index:]
        
        # Train LSTM model
        lstm_config = config['models']['lstm']
        drift_model = SensorDriftLSTM(
            input_shape=(X_train.shape[1], X_train.shape[2]),
            units=lstm_config['units']
        )
        
        drift_model.build_model()
        drift_model.train(
            X_train, y_train,
            validation_split=0.2,
            epochs=lstm_config['epochs'],
            batch_size=lstm_config['batch_size'],
            verbose=0  # Quiet mode for pipeline
        )
        
        # Evaluate drift detection
        reconstruction_error = drift_model.evaluate_drift(X_test, y_test)
        
        # Save drift model
        drift_model_path = os.path.join(args.output_dir, 'models', 'drift_detector.h5')
        drift_model.model.save(drift_model_path)
        
        # Save drift results
        drift_error_path = os.path.join(args.output_dir, 'drift_reconstruction_error.npy')
        np.save(drift_error_path, reconstruction_error)
        
        # Plot drift error
        drift_plot_path = os.path.join(args.output_dir, 'plots', 'drift_error.png')
        drift_model.plot_drift_error(reconstruction_error, save_path=drift_plot_path)
        
        print(f"✓ Drift detection model trained")
        print(f"  - Mean drift error: {reconstruction_error.mean():.4f}")
        print(f"  - Model saved: {drift_model_path}")
        print(f"  - Plot saved: {drift_plot_path}")
    else:
        print("\n🧠 STEP 4: SENSOR DRIFT DETECTION (SKIPPED)")
    
    # Step 5: Gas Classification Model Training
    if not args.skip_classification:
        print("\n🎯 STEP 5: GAS CLASSIFICATION (DNN)")
        print("-" * 50)
        
        # Prepare classification data
        X_train, X_test, y_train, y_test = processor.prepare_classification_data(df_scaled)
        
        # One-hot encode labels
        y_train_cat, num_classes = prepare_classification_labels(y_train)
        y_test_cat, _ = prepare_classification_labels(y_test)
        
        # Train DNN model
        dnn_config = config['models']['dnn']
        classifier = GasClassificationDNN(
            input_dim=X_train.shape[1],
            num_classes=num_classes,
            hidden_layers=dnn_config['hidden_layers']
        )
        
        classifier.build_model()
        classifier.train(
            X_train, y_train_cat,
            validation_split=0.2,
            epochs=dnn_config['epochs'],
            batch_size=dnn_config['batch_size'],
            verbose=0  # Quiet mode for pipeline
        )
        
        # Evaluate classification
        test_loss, test_accuracy = classifier.evaluate(X_test, y_test_cat)
        
        # Save classification model
        classifier_path = os.path.join(args.output_dir, 'models', 'gas_classifier.h5')
        classifier.model.save(classifier_path)
        
        # Plot confusion matrix
        class_names = [f'Gas {i}' for i in range(1, num_classes + 1)]
        cm_plot_path = os.path.join(args.output_dir, 'plots', 'confusion_matrix.png')
        classifier.plot_confusion_matrix(X_test, y_test, class_names=class_names, save_path=cm_plot_path)
        
        # Generate classification report
        from sklearn.metrics import classification_report
        y_pred = classifier.predict_classes(X_test)
        class_report = classification_report(y_test, y_pred, output_dict=True)
        
        # Save classification report
        report_path = os.path.join(args.output_dir, 'classification_report.txt')
        with open(report_path, 'w') as f:
            f.write("GAS CLASSIFICATION REPORT\n")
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
        
        print(f"✓ Gas classification model trained")
        print(f"  - Test accuracy: {test_accuracy:.4f}")
        print(f"  - Model saved: {classifier_path}")
        print(f"  - Report saved: {report_path}")
    else:
        print("\n🎯 STEP 5: GAS CLASSIFICATION (SKIPPED)")
    
    # Step 6: Summary
    end_time = time.time()
    total_time = end_time - start_time
    
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print(f"Total execution time: {total_time:.2f} seconds")
    print(f"Results saved to: {args.output_dir}")
    print("\nGenerated files:")
    
    # List generated files
    for root, dirs, files in os.walk(args.output_dir):
        level = root.replace(args.output_dir, '').count(os.sep)
        indent = ' ' * 2 * level
        print(f"{indent}{os.path.basename(root)}/")
        subindent = ' ' * 2 * (level + 1)
        for file in files:
            print(f"{subindent}{file}")
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE! 🎉")
    print("=" * 80)


if __name__ == "__main__":
    main()
