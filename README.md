# GreenGrid Energy – Solar Power Forecasting

## 1. Project Overview

This project predicts next-day solar panel energy generation using weather information for Hyderabad, India.

Machine learning models use daily weather features to estimate solar generation in kWh.

## 2. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Requests
- OpenWeatherMap API
- Open-Meteo API

## 3. Dataset

The project uses `greengrid_weather_solar.csv`, containing 90 days of hourly weather and solar generation data.

Weather features:
- Temperature
- Cloud cover
- UV index
- Solar irradiance

Target:
- Next-day solar generation in kWh

The hourly dataset is transformed into a daily forecasting dataset.

## 4. Machine Learning and Evaluation

The project compares multiple regression models and selects the best model using validation MAE.

The data is divided chronologically:
- Training: 53 records
- Validation: 18 records
- Testing: 18 records

The test set is kept separate from model selection.

### Selected Model

- Model version: v4
- Selected model: Decision Tree Regressor (Depth 3)
- Validation MAE: 0.4594 kWh

### Held-Out Test Results

| Metric | Result |
|---|---:|
| Test MAE | 0.8014 kWh |
| Test RMSE | 1.0399 kWh |
| Test R² | -1.3739 |

**Acceptance status:** The required test MAE is 0.5 kWh or lower. The current test MAE is 0.8014 kWh, so this acceptance criterion has not yet been met.

## 5. Model Versioning and Experiment Tracking

The selected model and its metadata are saved separately.

Files:
- `output/models/weather_model_v4.joblib`
- `output/models/weather_model_v4_metadata.json`
- `output/weather_model_results.csv`
- `output/weather_experiment_summary.json`
- `output/weather_test_predictions.csv`

The experiment results record model comparisons and held-out test performance.

## 6. Live Weather Forecasting

The project fetches weather forecast information for Hyderabad.

- OpenWeatherMap provides temperature and cloud cover.
- Open-Meteo provides UV index and solar radiation.

The fetched weather information is saved in:

`output/live_weather.csv`

## 7. Daily Solar Prediction

The daily prediction script loads the versioned model and live weather data to predict next-day solar generation.

Output:

`output/daily_prediction.csv`

## 8. Seven-Day Forecast

The project generates a seven-day solar generation forecast using live weather forecast data.

Output files:
- `output/seven_day_forecast.csv`
- `output/seven_day_forecast.png`

## 9. Residual Analysis

Residual analysis is performed using held-out test predictions.

Output:

`output/weather_residual_plot.png`

Current test MAE: 0.8014 kWh.

## 10. Setup Instructions

Clone the repository:

```bash
git clone https://github.com/sudhavasureddy-max/GreenGrid-Energy.git
cd GreenGrid-Energy
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```text
OPENWEATHERMAP_API_KEY=your_api_key_here
```

Do not commit the `.env` file or expose your API key.

## 11. Run the Project

Prepare the daily forecasting dataset:

```bash
python src/prepare_weather_daily_data.py
```

Train, compare, and evaluate models:

```bash
python src/train_weather_models.py
```

Fetch live weather:

```bash
python src/fetch_live_weather.py
```

Generate daily prediction:

```bash
python src/daily_prediction.py
```

Generate seven-day forecast:

```bash
python src/seven_day_forecast.py
```

Perform residual analysis:

```bash
python src/residual_analysis.py
```

## 12. Limitations

- The available dataset contains only 90 days of hourly observations.
- The held-out test MAE is currently above the required threshold.
- Additional historical data and independent real-world validation are needed to improve confidence in model performance.
- Live predictions depend on external weather API availability.
- Automated scheduling and production deployment are not claimed as completed.

## 13. Project Status

The project includes daily data preparation, chronological train/validation/test splitting, model comparison, versioned model artifacts, held-out test evaluation, residual analysis, live weather integration, daily prediction, and seven-day forecasting.

The test MAE acceptance target remains pending further model improvement.