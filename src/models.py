"""
Models Module for Gas Sensor Array Drift Analysis

This module contains LSTM and DNN models for sensor drift detection
and gas classification tasks.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from typing import Tuple, Optional


class SensorDriftLSTM:
    """
    LSTM model for detecting sensor drift using time-series data.
    """
    
    def __init__(self, input_shape: Tuple[int, int], units: int = 64):
        """
        Initialize the LSTM model.
        
        Args:
            input_shape: Shape of input data (timesteps, features)
            units: Number of LSTM units
        """
        self.input_shape = input_shape
        self.units = units
        self.model = None
        self.history = None
    
    def build_model(self) -> Sequential:
        """
        Build and compile the LSTM model.
        
        Returns:
            Compiled Keras Sequential model
        """
        self.model = Sequential([
            LSTM(
                units=self.units,
                input_shape=self.input_shape,
                return_sequences=False
            ),
            Dropout(0.3),
            Dense(self.units, activation='relu'),
            Dense(self.input_shape[1])  # Predict next batch feature vector
        ])
        
        self.model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )
        
        return self.model
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              validation_split: float = 0.2, epochs: int = 40, 
              batch_size: int = 16, verbose: int = 1) -> dict:
        """
        Train the LSTM model.
        
        Args:
            X_train: Training sequences
            y_train: Training targets
            validation_split: Fraction of training data for validation
            epochs: Number of training epochs
            batch_size: Batch size for training
            verbose: Verbosity mode
            
        Returns:
            Training history
        """
        if self.model is None:
            self.build_model()
        
        print("Training LSTM model...")
        self.history = self.model.fit(
            X_train, y_train,
            validation_split=validation_split,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose
        )
        
        return self.history.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the trained model.
        
        Args:
            X: Input sequences
            
        Returns:
            Predictions
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        return self.model.predict(X)
    
    def evaluate_drift(self, X_test: np.ndarray, y_test: np.ndarray) -> np.ndarray:
        """
        Evaluate sensor drift by computing reconstruction error.
        
        Args:
            X_test: Test sequences
            y_test: Test targets
            
        Returns:
            Reconstruction error for each sample
        """
        y_pred = self.predict(X_test)
        reconstruction_error = np.mean(np.abs(y_pred - y_test), axis=1)
        
        return reconstruction_error
    
    def plot_drift_error(self, reconstruction_error: np.ndarray, 
                        save_path: Optional[str] = None) -> None:
        """
        Plot drift error over time.
        
        Args:
            reconstruction_error: Array of reconstruction errors
            save_path: Optional path to save the plot
        """
        plt.figure(figsize=(10, 5))
        plt.plot(reconstruction_error, label="Drift Error")
        plt.xlabel("Time Index (Test Batches)")
        plt.ylabel("Mean Absolute Error")
        plt.title("Sensor Drift Over Time (LSTM Reconstruction Error)")
        plt.legend()
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def summary(self) -> None:
        """Print model summary."""
        if self.model is None:
            self.build_model()
        self.model.summary()


class GasClassificationDNN:
    """
    Deep Neural Network for gas classification.
    """
    
    def __init__(self, input_dim: int, num_classes: int, 
                 hidden_layers: list = [256, 128, 64]):
        """
        Initialize the DNN model.
        
        Args:
            input_dim: Number of input features
            num_classes: Number of gas classes
            hidden_layers: List of hidden layer sizes
        """
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_layers = hidden_layers
        self.model = None
        self.history = None
    
    def build_model(self) -> Sequential:
        """
        Build and compile the DNN model.
        
        Returns:
            Compiled Keras Sequential model
        """
        self.model = Sequential()
        
        # Input layer
        self.model.add(Dense(self.hidden_layers[0], 
                            activation='relu', 
                            input_shape=(self.input_dim,)))
        self.model.add(Dropout(0.4))
        
        # Hidden layers
        for units in self.hidden_layers[1:]:
            self.model.add(Dense(units, activation='relu'))
            self.model.add(Dropout(0.3))
        
        # Output layer
        self.model.add(Dense(self.num_classes, activation='softmax'))
        
        self.model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              validation_split: float = 0.2, epochs: int = 30, 
              batch_size: int = 32, verbose: int = 1) -> dict:
        """
        Train the DNN model.
        
        Args:
            X_train: Training features
            y_train: Training labels (one-hot encoded)
            validation_split: Fraction of training data for validation
            epochs: Number of training epochs
            batch_size: Batch size for training
            verbose: Verbosity mode
            
        Returns:
            Training history
        """
        if self.model is None:
            self.build_model()
        
        print("Training DNN model...")
        self.history = self.model.fit(
            X_train, y_train,
            validation_split=validation_split,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose
        )
        
        return self.history.history
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Tuple[float, float]:
        """
        Evaluate the model on test data.
        
        Args:
            X_test: Test features
            y_test: Test labels (one-hot encoded)
            
        Returns:
            Tuple of (test_loss, test_accuracy)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        return self.model.evaluate(X_test, y_test, verbose=0)
    
    def predict_classes(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.
        
        Args:
            X: Input features
            
        Returns:
            Predicted class labels
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        predictions = self.model.predict(X)
        return np.argmax(predictions, axis=1)
    
    def plot_confusion_matrix(self, X_test: np.ndarray, y_test: np.ndarray, 
                             class_names: Optional[list] = None,
                             save_path: Optional[str] = None) -> None:
        """
        Plot confusion matrix for classification results.
        
        Args:
            X_test: Test features
            y_test: True class labels (not one-hot encoded)
            class_names: Optional list of class names
            save_path: Optional path to save the plot
        """
        y_pred = self.predict_classes(X_test)
        
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, 
                                    display_labels=class_names)
        disp.plot(cmap="Blues")
        plt.title("Gas Classification Confusion Matrix")
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def summary(self) -> None:
        """Print model summary."""
        if self.model is None:
            self.build_model()
        self.model.summary()


def prepare_classification_labels(y: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Prepare labels for classification (one-hot encoding).
    
    Args:
        y: Class labels
        
    Returns:
        Tuple of (one-hot encoded labels, number of classes)
    """
    num_classes = len(np.unique(y))
    y_cat = to_categorical(y, num_classes)
    return y_cat, num_classes
