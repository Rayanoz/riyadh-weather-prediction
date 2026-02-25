"""
Comprehensive evaluation script for Riyadh Weather Prediction model.
Includes baseline comparisons, seasonal analysis, and time-series cross-validation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from model import WeatherPredictor
from data_generator import generate_mock_weather_data

def evaluate_model():
    print("=" * 60)
    print("        Riyadh Weather ML Solution Evaluation")
    print("=" * 60)

    # 1. Generate Evaluation Dataset (2 years for better seasonal coverage)
    print("\n[1] Generating 2 years of evaluation data...")
    df = generate_mock_weather_data(num_days=730)
    
    # 2. Persistence Baseline Comparison
    # Persistence model: Tomorrow's temp = Today's temp
    print("\n[2] Computing Persistence Baseline...")
    y_actual = df['next_day_temperature'].values
    y_persistence = df['temperature'].values
    
    base_mae = mean_absolute_error(y_actual, y_persistence)
    base_rmse = np.sqrt(mean_squared_error(y_actual, y_persistence))
    
    print(f"    Baseline (Persistence) MAE: {base_mae:.2f}°C")
    print(f"    Baseline (Persistence) RMSE: {base_rmse:.2f}°C")

    # 3. Model Training and Evaluation
    print("\n[3] Training and Evaluating ML Model...")
    predictor = WeatherPredictor(n_estimators=100)
    # Force n_jobs=1 to avoid potential multiprocess issues in this environment
    predictor.model.set_params(n_jobs=1)
    
    metrics = predictor.fit(df)
    print(f"    ML Model MAE: {metrics['mae']:.2f}°C")
    print(f"    ML Model RMSE: {metrics['rmse']:.2f}°C")
    print(f"    ML Model R²: {metrics['r2']:.3f}")
    
    improvement = (base_mae - metrics['mae']) / base_mae * 100
    print(f"\n    >> ML model improves over baseline by {improvement:.1f}% in MAE")

    # 4. Time-Series Cross Validation
    print("\n[4] Performing Time-Series Cross-Validation...")
    tscv = TimeSeriesSplit(n_splits=5)
    X = df[predictor.feature_columns].values
    y = df[predictor.target_column].values
    
    cv_scores = []
    for train_index, test_index in tscv.split(X):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        
        # We need to scale but the Predictor class handles its own internal splits.
        # For CV, we'll do a quick manual fit/eval
        temp_predictor = WeatherPredictor(n_estimators=50)
        temp_predictor.model.set_params(n_jobs=1)
        
        # Scaling
        X_train_scaled = temp_predictor.scaler.fit_transform(X_train)
        X_test_scaled = temp_predictor.scaler.transform(X_test)
        
        temp_predictor.model.fit(X_train_scaled, y_train)
        y_pred = temp_predictor.model.predict(X_test_scaled)
        cv_scores.append(mean_absolute_error(y_test, y_pred))
    
    print(f"    CV MAE Scores: {['%.2f' % s for s in cv_scores]}")
    print(f"    Average CV MAE: {np.mean(cv_scores):.2f}°C (+/- {np.std(cv_scores):.2f})")

    # 5. Seasonal Error Analysis
    print("\n[5] Seasonal Error Analysis...")
    df['month'] = df['date'].dt.month
    
    # Get predictions for the whole dataset to analyze residuals
    all_preds = predictor.predict(df)
    df['residuals'] = np.abs(df['next_day_temperature'] - all_preds)
    
    seasonal_mae = df.groupby('month')['residuals'].mean()
    
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    print("    Monthly MAE Breakdown:")
    for month_idx, mae in seasonal_mae.items():
        bar = "█" * int(mae * 5)
        print(f"    {months[month_idx-1]:3}: {bar} {mae:.2f}°C")

    # 6. Feature Importance
    print("\n[6] Final Feature Importance:")
    importance = predictor.get_feature_importance()
    for _, row in importance.iterrows():
        bar = "█" * int(row['importance'] * 50)
        print(f"    {row['feature']:15s} {bar} {row['importance']:.3f}")

    print("\n" + "=" * 60)
    print("Evaluation Complete")
    print("=" * 60)

if __name__ == "__main__":
    evaluate_model()
