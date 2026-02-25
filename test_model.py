from data_generator import generate_mock_weather_data
from model import WeatherPredictor
import time

def test_simple_run():
    print("Generating 100 days of data...")
    df = generate_mock_weather_data(100)
    
    print("Initializing predictor with n_jobs=1...")
    predictor = WeatherPredictor(n_estimators=10, random_state=42)
    predictor.model.set_params(n_jobs=1)
    
    print("Fitting model...")
    start_time = time.time()
    metrics = predictor.fit(df)
    end_time = time.time()
    
    print(f"Fit completed in {end_time - start_time:.2f} seconds")
    print(f"MAE: {metrics['mae']:.2f}")
    print(f"R2: {metrics['r2']:.3f}")

if __name__ == "__main__":
    test_simple_run()
