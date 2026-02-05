#!/usr/bin/env python3
"""
Riyadh Weather Prediction - Main Entry Point

Demonstrates ML-based weather trend prediction for Riyadh using mock data.
"""

from data_generator import generate_mock_weather_data
from model import WeatherPredictor


def main():
    print("=" * 60)
    print("Riyadh Weather Trend Prediction")
    print("=" * 60)
    
    # Generate mock weather data
    print("\n[1] Generating mock weather data for Riyadh...")
    df = generate_mock_weather_data(num_days=365)
    print(f"    Generated {len(df)} days of weather data")
    print(f"    Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    
    # Show sample data
    print("\n[2] Sample weather data (first 5 days):")
    sample = df[['date', 'temperature', 'humidity', 'wind_speed']].head()
    for _, row in sample.iterrows():
        print(f"    {row['date'].date()}: {row['temperature']:.1f}°C, "
              f"{row['humidity']:.0f}% humidity, {row['wind_speed']:.1f} km/h wind")
    
    # Train model
    print("\n[3] Training weather prediction model...")
    predictor = WeatherPredictor(n_estimators=100)
    metrics = predictor.fit(df)
    
    print(f"    Training samples: {metrics['train_samples']}")
    print(f"    Test samples: {metrics['test_samples']}")
    print("\n    Model Performance:")
    print(f"    - Mean Absolute Error: {metrics['mae']:.2f}°C")
    print(f"    - Root Mean Square Error: {metrics['rmse']:.2f}°C")
    print(f"    - R² Score: {metrics['r2']:.3f}")
    
    # Feature importance
    print("\n[4] Feature Importance Rankings:")
    importance = predictor.get_feature_importance()
    for _, row in importance.iterrows():
        bar = "█" * int(row['importance'] * 50)
        print(f"    {row['feature']:15s} {bar} {row['importance']:.3f}")
    
    # Make predictions for recent days
    print("\n[5] Sample Predictions (last 5 days):")
    recent = df.tail(5).copy()
    predictions = predictor.predict(recent)
    
    for i, (_, row) in enumerate(recent.iterrows()):
        actual = row['next_day_temperature']
        predicted = predictions[i]
        error = abs(actual - predicted)
        print(f"    {row['date'].date()}: Predicted {predicted:.1f}°C, "
              f"Actual {actual:.1f}°C (error: {error:.1f}°C)")
    
    print("\n" + "=" * 60)
    print("Prediction complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
