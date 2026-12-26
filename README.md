# GreenGrid Energy – Solar Power Forecasting

## 1. Project Overview

This project predicts solar panel energy generation using weather information for Hyderabad, India.

The project uses machine learning to estimate daily solar energy generation in kWh.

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
- Daily solar generation in kWh

## 4. Machine Learning Model

The selected model is Linear Regression (Version 3).

The dataset was divided chronologically:
- Training: 54 records
- Validation: 18 records
- Testing: 18 records

### Model Evaluation

| Metric | Result |
|---|---:|
| Validation MAE | 0.0079 kWh |
| Test MAE | 0.013132 kWh |
| Test RMSE | 0.015262 kWh |
| Test R² | 0.999489 |

The held-out test MAE is below the project target of 0.5 kWh on this dataset.

## 5. Live Weather Forecasting

The project fetches weather forecast information for Hyderabad.

- OpenWeatherMap provides temperature and cloud cover.
- Open-Meteo provides UV index and solar radiation.

The fetched weather information is saved in `output/live_weather.csv`.

## 6. Daily Solar Prediction

The daily prediction script uses the saved model and live weather data to predict solar generation.

Output file:

`output/daily_prediction.csv`

## 7. Seven-Day Forecast

The project generates a seven-day solar energy forecast using live weather forecast data.

Output files:

- `output/seven_day_forecast.csv`
- `output/seven_day_forecast.png`

## 8. Model Evaluation Evidence

The project generates:

- `output/weather_test_evaluation.json`
- `output/weather_residual_plot.png`
- `output/weather_experiment_log.csv`
- `output/models/weather_model_v3.joblib`
- `output/models/weather_model_v3_metadata.json`

## 9. Setup Instructions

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

Create a `.env` file in the project root and add your API key:

```text
OPENWEATHERMAP_API_KEY=your_api_key_here
```

## 10. Run the Project

Prepare the daily dataset:

```bash
python src/prepare_weather_daily_data.py
```

Train and evaluate models:

```bash
python src/train_weather_models.py
```

Save the selected model:

```bash
python src/save_weather_model.py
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

Evaluate the test set:

```bash
python src/evaluate_weather_test.py
```

Log the experiment:

```bash
python src/log_weather_experiments.py
```

## 11. Limitations

- Model performance is evaluated on the available 90-day dataset.
- Independent real-world validation is still required.
- The seven-day forecast uses Open-Meteo weather data.
- Live predictions depend on external weather API availability.
- Automated scheduling and deployment are not claimed as completed.

## 12. Project Status

The current project includes data preparation, model training, validation, held-out test evaluation, model versioning, live weather integration, daily prediction, seven-day forecasting, and experiment logging.