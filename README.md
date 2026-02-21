# Gas Sensor Array Drift Analysis

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.8%2B-orange.svg)](https://tensorflow.org)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A comprehensive machine learning project for analyzing gas sensor array drift at different concentrations. This project implements deep learning models for sensor drift detection and gas classification using time-series analysis and neural networks.

## 🎯 Project Overview

This project addresses the critical challenge of sensor drift in gas sensor arrays, which affects the reliability and accuracy of gas detection systems over time. Using a dataset spanning 36 months with 13,910 measurements from 16 chemical gas sensors, we develop robust solutions for:

- **Sensor Drift Detection**: LSTM-based time-series models to detect and predict sensor degradation
- **Gas Classification**: Deep Neural Networks for accurate gas type identification
- **Temporal Analysis**: Batch-aware processing to preserve temporal dependencies

## 📊 Dataset

The Gas Sensor Array Drift Dataset contains:
- **13,910 measurements** from 16 chemical gas sensors
- **6 distinct gases** at various concentration levels
- **10 temporal batches** representing different aging stages
- **128 extracted features** per measurement (8 features × 16 sensors)
- **36 months** of continuous operation

### Dataset Structure
```
class_id;concentration_ppmv: feature1_id:value; feature2_id:value ... feature128_id:value
```

- `class_id`: Gas type (1-6)
- `concentration_ppmv`: Gas concentration in parts per million
- `features`: LibSVM-style sensor response features

## 🏗️ Project Structure

```
gas-sensor-array-drift/
├── src/                          # Source code modules
│   ├── __init__.py              # Package initialization
│   ├── data_loader.py           # Data loading and validation
│   ├── data_processor.py        # Data preprocessing and scaling
│   ├── exploratory_analysis.py  # EDA and visualization
│   └── models.py                # LSTM and DNN models
├── data/                        # Data directory
│   ├── raw/                     # Original batch files
│   ├── processed/               # Processed datasets
│   └── external/                # External datasets
├── models/                      # Trained model checkpoints
├── notebooks/                   # Jupyter notebooks
│   └── exploratory_analysis.ipynb
├── scripts/                     # Training and evaluation scripts
│   ├── train_drift_detector.py
│   ├── train_gas_classifier.py
│   └── run_full_pipeline.py
├── tests/                       # Unit tests
├── docs/                        # Documentation
├── config/                      # Configuration files
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- TensorFlow 2.8 or higher
- Git

### Installation

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/gas-sensor-array-drift.git
cd gas-sensor-array-drift
```

2. **Create a virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Download the dataset:**
   - Download the Gas Sensor Array Drift Dataset from [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Gas+Sensor+Array+Drift+Dataset+at+Different+Concentrations)
   - Extract the batch files to `data/raw/`

### Basic Usage

```python
from src.data_loader import read_all_batches
from src.data_processor import DataProcessor
from src.exploratory_analysis import GasSensorEDA
from src.models import SensorDriftLSTM, GasClassificationDNN

# Load and validate data
df = read_all_batches('data/raw/')
processor = DataProcessor()

# Perform exploratory analysis
eda = GasSensorEDA(df)
eda.generate_eda_report()

# Process data for modeling
df_clean = processor.clean_data(df)
df_scaled, scaler = processor.scale_features(df_clean, train_batches=[1,2,3,4,5,6])

# Split data
train_df, val_df, test_df = processor.batch_aware_split(
    df_scaled, 
    train_batches=[1,2,3,4,5,6],
    val_batches=[7,8],
    test_batches=[9,10]
)
```

## 🧠 Models

### 1. Sensor Drift Detection (LSTM)

Our LSTM model detects sensor drift by learning temporal patterns across batches:

```python
from src.models import SensorDriftLSTM

# Prepare time-series data
agg_df = processor.aggregate_by_batch(df_scaled)
X_seq, y_seq = processor.create_sequences(agg_df.drop('batch_id', axis=1).values)

# Train drift detector
drift_model = SensorDriftLSTM(input_shape=(X_seq.shape[1], X_seq.shape[2]))
drift_model.train(X_seq, y_seq)

# Detect drift
reconstruction_error = drift_model.evaluate_drift(X_test, y_test)
drift_model.plot_drift_error(reconstruction_error)
```

### 2. Gas Classification (DNN)

Deep Neural Network for gas type classification:

```python
from src.models import GasClassificationDNN, prepare_classification_labels

# Prepare classification data
X_train, X_test, y_train, y_test = processor.prepare_classification_data(df_scaled)
y_train_cat, num_classes = prepare_classification_labels(y_train)
y_test_cat, _ = prepare_classification_labels(y_test)

# Train classifier
classifier = GasClassificationDNN(input_dim=128, num_classes=num_classes)
classifier.train(X_train, y_train_cat)

# Evaluate
test_loss, test_accuracy = classifier.evaluate(X_test, y_test_cat)
classifier.plot_confusion_matrix(X_test, y_test)
```

## 📈 Key Features

### Exploratory Data Analysis
- **Class Distribution Analysis**: Visualize gas type and concentration distributions
- **Temporal Drift Visualization**: Track sensor behavior changes across batches
- **Feature Correlation Analysis**: Identify relationships between sensor responses
- **PCA Drift Detection**: Dimensionality reduction for drift visualization

### Data Processing
- **Batch-Aware Scaling**: Prevents data leakage from future batches
- **Temporal Aggregation**: Creates time-series data for drift modeling
- **Sequence Generation**: Prepares data for LSTM training with sliding windows

### Model Evaluation
- **Reconstruction Error Analysis**: Quantifies sensor drift over time
- **Classification Metrics**: Accuracy, confusion matrix for gas identification
- **Temporal Validation**: Time-ordered train-test splits for realistic evaluation

## 🎯 Results

### Sensor Drift Detection
- **LSTM Architecture**: 64 units with dropout regularization
- **Reconstruction Error**: Effectively captures temporal drift patterns
- **Predictive Capability**: Early detection of sensor degradation

### Gas Classification
- **DNN Architecture**: 256-128-64 hidden units with dropout
- **Classification Accuracy**: High accuracy across 6 gas types
- **Robustness**: Handles sensor variability and drift effects

## 🔧 Configuration

Key parameters can be adjusted in `config/config.yaml`:

```yaml
data:
  n_features: 128
  train_batches: [1,2,3,4,5,6]
  val_batches: [7,8]
  test_batches: [9,10]

models:
  lstm:
    units: 64
    dropout: 0.3
    epochs: 40
    batch_size: 16
  
  dnn:
    hidden_layers: [256, 128, 64]
    dropout: [0.4, 0.3, 0.3]
    epochs: 30
    batch_size: 32
```

## 📚 Documentation

- [API Reference](docs/api_reference.md)
- [Model Architecture](docs/model_architecture.md)
- [Data Processing Pipeline](docs/data_pipeline.md)
- [Experimental Results](docs/results.md)

## 🧪 Testing

Run the test suite:

```bash
python -m pytest tests/
```

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for details.

### Development Setup

```bash
git clone https://github.com/yourusername/gas-sensor-array-drift.git
cd gas-sensor-array-drift
pip install -r requirements.txt
pip install -r requirements-dev.txt  # Development dependencies
pre-commit install
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **UCI Machine Learning Repository** for providing the Gas Sensor Array Drift Dataset
- **AAI-530 Course** at University of San Diego for project guidance
- **TensorFlow Team** for the deep learning framework
- **Scikit-learn** for data processing utilities

## 📧 Contact

- **Project Team**: AAI-530 Group 7
- **Email**: contact@example.com
- **Issues**: [GitHub Issues](https://github.com/yourusername/gas-sensor-array-drift/issues)

## 🔄 Citation

If you use this project in your research, please cite:

```bibtex
@software{gas_sensor_drift_2024,
  title={Gas Sensor Array Drift Analysis},
  author={AAI-530 Group 7},
  year={2024},
  url={https://github.com/yourusername/gas-sensor-array-drift}
}
```

---

**Note**: This project was developed as part of the Data Analytics and Internet of Things (AAI-530) course at the University of San Diego.
