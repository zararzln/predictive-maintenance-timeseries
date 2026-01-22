"""
XGBoost model for time series forecasting and RUL prediction.

Treats time series as supervised learning problem with engineered features.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib


class XGBoostForecaster:
    """
    XGBoost-based forecaster for industrial time series.
    
    Features:
    - Lag features for temporal context
    - Rolling statistics
    - Trend features
    - Cyclic features (hour, day of week)
    """
    
    def __init__(
        self,
        forecast_horizon: int = 24,
        n_lag_features: int = 10,
        enable_feature_importance: bool = True,
        **xgb_params
    ):
        """
        Initialize XGBoost forecaster.
        
        Args:
            forecast_horizon: Number of time steps ahead to predict
            n_lag_features: Number of lag features to create
            enable_feature_importance: Calculate feature importance
            **xgb_params: XGBoost hyperparameters
        """
        self.forecast_horizon = forecast_horizon
        self.n_lag_features = n_lag_features
        self.enable_feature_importance = enable_feature_importance
        
        # Default XGBoost parameters optimized for time series
        default_params = {
            'objective': 'reg:squarederror',
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 200,
            'min_child_weight': 3,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'gamma': 0.1,
            'reg_alpha': 0.01,
            'reg_lambda': 1.0,
            'random_state': 42,
            'n_jobs': -1
        }
        
        # Override with user params
        default_params.update(xgb_params)
        
        self.model = xgb.XGBRegressor(**default_params)
        self.feature_importance_ = None
        self.feature_names_ = None
    
    def create_features(self, df: pd.DataFrame, target_col: str = 'vibration') -> pd.DataFrame:
        """
        Create features for XGBoost from time series data.
        
        Features:
        - Lag features (t-1, t-2, ..., t-n)
        - Rolling statistics (mean, std, min, max)
        - Time-based features (hour, day of week)
        - Trend features
        """
        features = df.copy()
        
        # Sort by timestamp
        features = features.sort_values('timestamp')
        
        # Extract time features
        features['hour'] = features['timestamp'].dt.hour
        features['day_of_week'] = features['timestamp'].dt.dayofweek
        features['day_of_month'] = features['timestamp'].dt.day
        features['month'] = features['timestamp'].dt.month
        
        # Cyclic encoding for time features
        features['hour_sin'] = np.sin(2 * np.pi * features['hour'] / 24)
        features['hour_cos'] = np.cos(2 * np.pi * features['hour'] / 24)
        features['dow_sin'] = np.sin(2 * np.pi * features['day_of_week'] / 7)
        features['dow_cos'] = np.cos(2 * np.pi * features['day_of_week'] / 7)
        
        # Lag features
        for lag in range(1, self.n_lag_features + 1):
            features[f'{target_col}_lag_{lag}'] = features[target_col].shift(lag)
        
        # Rolling statistics (1 hour = 60 points at 1min sampling)
        for window in [60, 180, 360]:  # 1hr, 3hrs, 6hrs
            features[f'{target_col}_rolling_mean_{window}'] = \
                features[target_col].rolling(window=window, min_periods=1).mean()
            features[f'{target_col}_rolling_std_{window}'] = \
                features[target_col].rolling(window=window, min_periods=1).std()
            features[f'{target_col}_rolling_min_{window}'] = \
                features[target_col].rolling(window=window, min_periods=1).min()
            features[f'{target_col}_rolling_max_{window}'] = \
                features[target_col].rolling(window=window, min_periods=1).max()
        
        # Rate of change
        features[f'{target_col}_roc_1'] = features[target_col].diff(1)
        features[f'{target_col}_roc_10'] = features[target_col].diff(10)
        features[f'{target_col}_roc_60'] = features[target_col].diff(60)
        
        # Trend (linear fit over window)
        for window in [60, 360]:
            features[f'{target_col}_trend_{window}'] = \
                features[target_col].rolling(window=window).apply(
                    lambda x: np.polyfit(np.arange(len(x)), x, 1)[0] if len(x) == window else 0,
                    raw=True
                )
        
        # Drop NaN values from rolling/lag operations
        features = features.dropna()
        
        return features
    
    def prepare_data(
        self,
        features: pd.DataFrame,
        target_col: str = 'vibration'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare features and target for training.
        
        Args:
            features: DataFrame with engineered features
            target_col: Column to predict
            
        Returns:
            Tuple of (X, y)
        """
        # Exclude non-feature columns
        exclude_cols = ['timestamp', 'equipment_id', target_col]
        feature_cols = [col for col in features.columns if col not in exclude_cols]
        
        X = features[feature_cols].values
        y = features[target_col].values
        
        # Store feature names for importance analysis
        self.feature_names_ = feature_cols
        
        return X, y
    
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        verbose: bool = True
    ):
        """
        Train XGBoost model.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            verbose: Print training progress
        """
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))
        
        self.model.fit(
            X_train,
            y_train,
            eval_set=eval_set,
            verbose=verbose
        )
        
        # Calculate feature importance
        if self.enable_feature_importance and self.feature_names_ is not None:
            importance = self.model.feature_importances_
            self.feature_importance_ = pd.DataFrame({
                'feature': self.feature_names_,
                'importance': importance
            }).sort_values('importance', ascending=False)
        
        if verbose:
            print("\nTraining complete!")
            if X_val is not None:
                val_pred = self.predict(X_val)
                val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
                val_mae = mean_absolute_error(y_val, val_pred)
                print(f"Validation RMSE: {val_rmse:.4f}")
                print(f"Validation MAE: {val_mae:.4f}")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X)
    
    def predict_rul(
        self,
        current_features: np.ndarray,
        failure_threshold: float = 2.0,
        max_horizon: int = 14 * 24 * 60  # 14 days at 1min sampling
    ) -> float:
        """
        Predict Remaining Useful Life (RUL) in time steps.
        
        Strategy: Iteratively predict future values until threshold exceeded.
        
        Args:
            current_features: Current feature vector
            failure_threshold: Vibration threshold indicating failure
            max_horizon: Maximum prediction horizon
            
        Returns:
            RUL in time steps (convert to hours/days as needed)
        """
        features = current_features.copy()
        
        for step in range(max_horizon):
            prediction = self.model.predict(features.reshape(1, -1))[0]
            
            if prediction >= failure_threshold:
                return step
            
            # Update features for next prediction
            # This is simplified - in production would update all lag/rolling features
            features = self._update_features_for_next_step(features, prediction)
        
        return max_horizon  # Did not reach failure within horizon
    
    def _update_features_for_next_step(
        self,
        features: np.ndarray,
        new_value: float
    ) -> np.ndarray:
        """
        Update feature vector for next time step prediction.
        
        Simplified version - shifts lag features.
        """
        updated = features.copy()
        
        # Shift lag features (assuming first n features are lags)
        for i in range(self.n_lag_features - 1):
            updated[i] = updated[i + 1]
        updated[self.n_lag_features - 1] = new_value
        
        return updated
    
    def detect_anomalies(
        self,
        X: np.ndarray,
        y: np.ndarray,
        threshold: float = 0.95
    ) -> np.ndarray:
        """
        Detect anomalies based on prediction error.
        
        Args:
            X: Features
            y: Actual values
            threshold: Percentile threshold for anomaly (0.95 = top 5%)
            
        Returns:
            Binary array (1 = anomaly, 0 = normal)
        """
        predictions = self.predict(X)
        errors = np.abs(y - predictions)
        
        threshold_value = np.percentile(errors, threshold * 100)
        anomalies = (errors > threshold_value).astype(int)
        
        return anomalies
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get top N most important features.
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            DataFrame with features and importance scores
        """
        if self.feature_importance_ is None:
            raise ValueError("Model not trained or feature importance not enabled")
        
        return self.feature_importance_.head(top_n)
    
    def save(self, filepath: str):
        """Save model to file."""
        joblib.dump({
            'model': self.model,
            'feature_names': self.feature_names_,
            'feature_importance': self.feature_importance_,
            'params': {
                'forecast_horizon': self.forecast_horizon,
                'n_lag_features': self.n_lag_features
            }
        }, filepath)
        print(f"Model saved to: {filepath}")
    
    @classmethod
    def load(cls, filepath: str):
        """Load model from file."""
        data = joblib.load(filepath)
        
        forecaster = cls(
            forecast_horizon=data['params']['forecast_horizon'],
            n_lag_features=data['params']['n_lag_features']
        )
        forecaster.model = data['model']
        forecaster.feature_names_ = data['feature_names']
        forecaster.feature_importance_ = data['feature_importance']
        
        print(f"Model loaded from: {filepath}")
        return forecaster


if __name__ == "__main__":
    # Example usage
    print("XGBoost Forecaster - Example Usage")
    print("="*50)
    
    # This would normally load real data
    # Here we show the API
    
    print("\n1. Initialize forecaster")
    forecaster = XGBoostForecaster(
        forecast_horizon=24,
        n_lag_features=10,
        max_depth=6,
        n_estimators=200
    )
    
    print("\n2. Create features from time series")
    print("   features = forecaster.create_features(df, target_col='vibration')")
    
    print("\n3. Prepare data")
    print("   X, y = forecaster.prepare_data(features)")
    
    print("\n4. Train model")
    print("   forecaster.fit(X_train, y_train, X_val, y_val)")
    
    print("\n5. Make predictions")
    print("   predictions = forecaster.predict(X_test)")
    
    print("\n6. Predict RUL")
    print("   rul = forecaster.predict_rul(current_features)")
    
    print("\n7. Get feature importance")
    print("   importance = forecaster.get_feature_importance(top_n=10)")
    
    print("\n8. Save model")
    print("   forecaster.save('models/xgboost_forecaster.pkl')")
