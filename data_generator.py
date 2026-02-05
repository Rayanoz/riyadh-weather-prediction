"""
Mock weather data generator for Riyadh, Saudi Arabia.
Generates realistic weather patterns based on Riyadh's desert climate.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def generate_mock_weather_data(num_days: int = 365, seed: int = 42) -> pd.DataFrame:
    """
    Generate mock weather data for Riyadh.
    
    Riyadh has a hot desert climate with:
    - Summer (Jun-Aug): Very hot, 40-45°C
    - Winter (Dec-Feb): Mild, 15-25°C
    - Low humidity year-round
    - Minimal rainfall
    
    Args:
        num_days: Number of days of data to generate
        seed: Random seed for reproducibility
        
    Returns:
        DataFrame with weather features and target variable
    """
    np.random.seed(seed)
    
    # Generate date range
    start_date = datetime(2024, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(num_days)]
    
    # Day of year for seasonal patterns
    day_of_year = np.array([d.timetuple().tm_yday for d in dates])
    
    # Temperature: Seasonal pattern with noise
    # Peak in July (day ~190), lowest in January (day ~15)
    seasonal_temp = 30 + 15 * np.sin(2 * np.pi * (day_of_year - 105) / 365)
    temperature = seasonal_temp + np.random.normal(0, 3, num_days)
    
    # Humidity: Lower in summer, slightly higher in winter
    seasonal_humidity = 35 - 15 * np.sin(2 * np.pi * (day_of_year - 105) / 365)
    humidity = np.clip(seasonal_humidity + np.random.normal(0, 8, num_days), 5, 70)
    
    # Wind speed: More variable, slight seasonal pattern
    wind_speed = 15 + 5 * np.sin(2 * np.pi * day_of_year / 365) + np.random.exponential(5, num_days)
    
    # Pressure: Inverse relationship with temperature
    pressure = 1015 - 0.3 * (temperature - 30) + np.random.normal(0, 3, num_days)
    
    # Cloud cover: Generally low, occasional increases
    cloud_cover = np.clip(np.random.exponential(10, num_days), 0, 100)
    
    # Target: Next day's temperature
    next_day_temp = np.roll(temperature, -1)
    next_day_temp[-1] = temperature[-1] + np.random.normal(0, 2)
    
    df = pd.DataFrame({
        'date': dates,
        'day_of_year': day_of_year,
        'temperature': temperature,
        'humidity': humidity,
        'wind_speed': wind_speed,
        'pressure': pressure,
        'cloud_cover': cloud_cover,
        'next_day_temperature': next_day_temp
    })
    
    return df


def get_feature_columns() -> list:
    """Return list of feature column names."""
    return ['day_of_year', 'temperature', 'humidity', 'wind_speed', 'pressure', 'cloud_cover']


def get_target_column() -> str:
    """Return target column name."""
    return 'next_day_temperature'


if __name__ == "__main__":
    # Generate sample data
    df = generate_mock_weather_data(30)
    print("Sample Riyadh Weather Data:")
    print(df.head(10).to_string(index=False))
