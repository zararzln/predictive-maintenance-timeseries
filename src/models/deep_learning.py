"""
LSTM model for time series forecasting.

Uses recurrent neural networks to capture temporal dependencies.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import Tuple, Optional
import json


class LSTMForecaster:
    """
    LSTM-based time series forecaster.
    
    Architecture:
    - LSTM layers with dropout
    - Dense output layer
    - Optimized for multivariate time series
    """
    
    def __init__(
        self,
        sequence_length: int = 60,
        n_features: int = 8,
        lstm_units: int = 64,
        dropout_rate: float = 0.2,
        learning_rate: float = 0.001
    ):
        """
        Initialize LSTM forecaster.
        
        Args:
            sequence_length: Number of time steps to look back
            n_features: Number of sensor features
            lstm_units: Number of LSTM units per layer
            dropout_rate: Dropout rate for regularization
            learning_rate: Learning rate for optimizer
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        
        self.model = self._build_model()
        self.history = None
    
    def _build_model(self) -> keras.Model:
        """Build LSTM model architecture."""
        model = keras.Sequential([
            # First LSTM layer - returns sequences
            layers.LSTM(
                self.lstm_units,
                return_sequences=True,
                input_shape=(self.sequence_length, self.n_features)
            ),
            layers.Dropout(self.dropout_rate),
            
            # Second LSTM layer
            layers.LSTM(self.lstm_units // 2, return_sequences=False),
            layers.Dropout(self.dropout_rate),
            
            # Dense layers
            layers.Dense(32, activation='relu'),
            layers.Dropout(self.dropout_rate / 2),
            
            # Output layer
            layers.Dense(1)
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def prepare_sequences(
        self,
        data: np.ndarray,
        target: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM training.
        
        Args:
            data: Input features (n_samples, n_features)
            target: Target values (n_samples,)
            
        Returns:
            Tuple of (X_sequences, y_sequences)
        """
        X, y = [], []
        
        for i in range(len(data) - self.sequence_length):
            X.append(data[i:i + self.sequence_length])
            y.append(target[i + self.sequence_length])
        
        return np.array(X), np.array(y)
    
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 50,
        batch_size: int = 32,
        verbose: int = 1
    ):
        """
        Train LSTM model.
        
        Args:
            X_train: Training sequences (n_samples, sequence_length, n_features)
            y_train: Training targets (n_samples,)
            X_val: Validation sequences
            y_val: Validation targets
            epochs: Number of training epochs
            batch_size: Batch size
            verbose: Verbosity level
        """
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss' if X_val is not None else 'loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            )
        ]
        
        validation_data = (X_val, y_val) if X_val is not None else None
        
        self.history = self.model.fit(
            X_train,
            y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )
        
        if verbose:
            print("\nTraining complete!")
            final_loss = self.history.history['loss'][-1]
            print(f"Final training loss: {final_loss:.4f}")
            if X_val is not None:
                final_val_loss = self.history.history['val_loss'][-1]
                print(f"Final validation loss: {final_val_loss:.4f}")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Input sequences (n_samples, sequence_length, n_features)
            
        Returns:
            Predictions (n_samples,)
        """
        predictions = self.model.predict(X, verbose=0)
        return predictions.flatten()
    
    def save(self, filepath: str):
        """Save model to file."""
        self.model.save(f"{filepath}.keras")
        
        # Save metadata
        metadata = {
            'sequence_length': self.sequence_length,
            'n_features': self.n_features,
            'lstm_units': self.lstm_units,
            'dropout_rate': self.dropout_rate,
            'learning_rate': self.learning_rate
        }
        
        with open(f"{filepath}_metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Model saved to: {filepath}")
    
    @classmethod
    def load(cls, filepath: str):
        """Load model from file."""
        # Load metadata
        with open(f"{filepath}_metadata.json", 'r') as f:
            metadata = json.load(f)
        
        # Create instance
        forecaster = cls(**metadata)
        
        # Load trained model
        forecaster.model = keras.models.load_model(f"{filepath}.keras")
        
        print(f"Model loaded from: {filepath}")
        return forecaster


if __name__ == "__main__":
    print("LSTM Forecaster - Example Usage")
    print("="*50)
    
    # Example with dummy data
    print("\nCreating dummy data...")
    n_samples = 1000
    n_features = 8
    sequence_length = 60
    
    # Random data for demonstration
    data = np.random.randn(n_samples, n_features)
    target = np.random.randn(n_samples)
    
    print(f"Data shape: {data.shape}")
    print(f"Target shape: {target.shape}")
    
    # Initialize model
    print("\nInitializing LSTM model...")
    forecaster = LSTMForecaster(
        sequence_length=sequence_length,
        n_features=n_features,
        lstm_units=64
    )
    
    print(f"Model architecture:")
    forecaster.model.summary()
    
    # Prepare sequences
    print("\nPreparing sequences...")
    X, y = forecaster.prepare_sequences(data, target)
    print(f"Sequence shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    # Split train/val
    split_idx = int(len(X) * 0.8)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    
    # Train
    print("\nTraining model...")
    forecaster.fit(
        X_train, y_train,
        X_val, y_val,
        epochs=5,
        batch_size=32,
        verbose=1
    )
    
    # Predict
    print("\nMaking predictions...")
    predictions = forecaster.predict(X_val)
    print(f"Predictions shape: {predictions.shape}")
    print(f"First 5 predictions: {predictions[:5]}")
