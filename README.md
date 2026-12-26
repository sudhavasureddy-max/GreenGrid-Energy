# GreenGrid Energy – Solar Power Forecasting

## 1. Project Overview

This project predicts solar panel energy generation using weather information for Hyderabad, India.

Machine learning models use daily weather features to estimate solar generation in kWh. The project includes model evaluation, versioned artifacts, live weather integration, daily predictions, and seven-day forecasting.

## 2. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Requests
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

The hourly dataset is aggregated into a daily forecasting dataset. Weather features and solar generation are aligned to the same date.

## 4. Machine Learning and Evaluation

Multiple regression models are compared. Model selection is based on validation MAE.

The data is divided chronologically:
- Training: 54 records
- Validation: 18 records
- Testing: 18 records

The test set is kept separate from model selection.

### Selected Model

- Model version: v5
- Selected model: Linear Regression
- Validation MAE: 0.0079 kWh

### Held-Out Test Results

| Metric | Result |
|---|---:|
| Test MAE | 0.0131 kWh |
| Test RMSE | 0.0153 kWh |
| Test R² | 0.9995 |

**Acceptance status:** The held-out test MAE is below the required threshold of 0.5 kWh on the available dataset.

These results should be interpreted cautiously because the dataset contains only 90 days of observations. Independent real-world validation is still needed to establish generalization performance.

## 5. Model Versioning and Experiment Tracking

The selected model and its metadata are saved separately.

Files:
- `output/models/weather_model_v5.joblib`
- `output/models/weather_model_v5_metadata.json`
- `output/weather_model_results.csv`
- `output/weather_experiment_summary.json`
- `output/weather_test_predictions.csv`

The experiment results record model comparisons, validation metrics, and held-out test performance.

## 6. Live Weather Forecasting

The project fetches weather forecast information for Hyderabad using the Open-Meteo API.

Weather information includes:
- Temperature
- Cloud cover
- UV index
- Solar radiation

The fetched weather information is saved in:

`output/live_weather.csv`

## 7. Daily Solar Prediction

The daily prediction script loads the versioned v5 model and weather forecast information to predict solar generation.

Output:

`output/daily_prediction.csv`

## 8. Seven-Day Forecast

The project generates a seven-day solar generation forecast using weather forecast data.

Output files:
- `output/seven_day_forecast.csv`
- `output/seven_day_forecast.png`

## 9. Residual Analysis

Residual analysis is performed using held-out test predictions.

Output:

`output/weather_residual_plot.png`

Held-out test MAE: 0.0131 kWh.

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

Generate