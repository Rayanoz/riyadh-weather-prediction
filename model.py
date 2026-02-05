"""
Weather prediction model using scikit-learn.
Predicts next-day temperature based on current weather conditions.
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import pandas as pd

from data_generator import get_feature_columns, get_target_column


class WeatherPredictor:
    """
    Machine learning model for predicting weather trends in Riyadh.
    Uses Random Forest Regression for robust predictions.
    """
    
    def __init__(self, n_estimators: int = 100, random_state: int = 42):
        """
        Initialize the weather predictor.
        
        Args:
            n_estimators: Number of trees in the random forest
            random_state: Random seed for reproducibility
        """
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1
        )
        self.scaler = StandardScaler()
        self.feature_columns = get_feature_columns()
        self.target_column = get_target_column()
        self.is_fitted = False
        
    def prepare_features(self, df: pd.DataFrame) -> np.ndarray:
        """Extract and prepare features from dataframe."""
        return df[self.feature_columns].values
    
    def fit(self, df: pd.DataFrame) -> dict:
        """
        Train the model on weather data.
        
        Args:
            df: DataFrame with weather features and target
            
        Returns:
            Dictionary with training metrics
        """
        X = self.prepare_features(df)
        y = df[self.target_column].values
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        self.model.fit(X_train_scaled, y_train)
        self.is_fitted = True
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        
        metrics = {
            'mae': mean_absolute_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'r2': r2_score(y_test, y_pred),
            'train_samples': len(X_train),
            'test_samples': len(X_test)
        }
        
        return metrics
    
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict next-day temperature.
        
        Args:
            df: DataFrame with weather features
            
        Returns:
            Array of predicted temperatures
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
            
        X = self.prepare_features(df)
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance rankings.
        
        Returns:
            DataFrame with feature names and importance scores
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted to get feature importance")
            
        importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model.feature_importances_
        })
        return importance.sort_values('importance', ascending=False)


if __name__ == "__main__":
    from data_generator import generate_mock_weather_data
    
    # Quick test
    df = generate_mock_weather_data(365)
    predictor = WeatherPredictor()
    metrics = predictor.fit(df)
    
    print("Model Performance:")
    print(f"  MAE: {metrics['mae']:.2f}°C")
    print(f"  RMSE: {metrics['rmse']:.2f}°C")
    print(f"  R²: {metrics['r2']:.3f}")
