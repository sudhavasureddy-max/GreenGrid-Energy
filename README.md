# GreenGrid Energy – Solar Power Forecasting

## 1. Project Overview

This project predicts daily solar panel energy generation using weather information for Hyderabad, India.

Machine learning models use daily weather features to estimate solar generation in kilowatt-hours (kWh). The project includes data preparation, model training, model evaluation, model versioning, live weather integration, daily predictions, seven-day forecasting, and batch deployment.

The main objective is to develop a machine learning solution that helps GreenGrid Energy understand and forecast solar energy generation using weather conditions.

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

### Weather Features

- Temperature
- Cloud cover
- UV index
- Solar irradiance

### Prediction Target

- Daily solar generation in kWh

The hourly dataset is aggregated into a daily forecasting dataset. Weather features and solar generation values are aligned by date for model training and evaluation.

## 4. Machine Learning and Evaluation

Multiple regression models are compared to identify the best-performing model.

Model selection is based on validation Mean Absolute Error (MAE).

The dataset is divided chronologically:

- Training: 54 records
- Validation: 18 records
- Testing: 18 records

The test dataset is kept separate from model selection to provide an independent evaluation within the available dataset.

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

**Acceptance Status:** The held-out test MAE is below the required threshold of 0.5 kWh on the available dataset.

These results should be interpreted cautiously because the dataset contains only 90 days of observations. Additional historical data and independent real-world validation are required to establish generalization performance.

## 5. Model Versioning and Experiment Tracking

The project maintains versioned machine learning model artifacts and metadata.

The final selected model is saved as:

- `output/models/weather_model_v5.joblib`
- `output/models/weather_model_v5_metadata.json`

Additional experiment and evaluation files include:

- `output/weather_model_results.csv`
- `output/weather_experiment_summary.json`
- `output/weather_test_predictions.csv`
- `output/weather_test_evaluation.json`

Model versioning helps track model selection, evaluation results, and saved model artifacts.

## 6. Live Weather Forecasting

The project fetches weather forecast information for Hyderabad using the Open-Meteo API.

The weather information includes:

- Temperature
- Cloud cover
- UV index
- Solar radiation

The fetched weather information is saved in:

`output/live_weather.csv`

This information is used by the daily and seven-day forecasting pipeline.

## 7. Daily Solar Prediction

The daily prediction script loads the versioned v5 model and weather forecast information to predict solar energy generation.

**Script:**

`src/daily_prediction.py`

**Execution command:**

```bash
python src/daily_prediction.py
```

**Output:**

`output/daily_prediction.csv`

The script generates a daily solar energy prediction using the selected model.

## 8. Seven-Day Solar Forecast

The project generates a seven-day solar generation forecast using weather forecast information and the trained v5 model.

**Script:**

`src/seven_day_forecast.py`

**Execution command:**

```bash
python src/seven_day_forecast.py
```

**Output files:**

- `output/seven_day_forecast.csv`
- `output/seven_day_forecast.png`

The forecast visualization displays predicted solar generation in kWh across seven forecast dates.

## 9. Residual Analysis

Residual analysis is performed using held-out test predictions to examine the differences between actual and predicted solar generation.

**Output:**

`output/weather_residual_plot.png`

### Held-Out Test Metrics

- MAE: 0.0131 kWh
- RMSE: 0.0153 kWh
- R²: 0.9995

Residual analysis helps understand model prediction errors and evaluate model performance.

## 10. Setup Instructions

### Clone the Repository

```bash
git clone https://github.com/sudhavasureddy-max/GreenGrid-Energy.git
cd GreenGrid-Energy
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

### Activate the Virtual Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## 11. Run the Project

### Step 1: Prepare the Daily Forecasting Dataset

```bash
python src/prepare_weather_daily_data.py
```

### Step 2: Train and Evaluate Models

```bash
python src/train_weather_models.py
```

### Step 3: Fetch Live Weather Information

```bash
python src/fetch_live_weather.py
```

### Step 4: Generate Daily Solar Prediction

```bash
python src/daily_prediction.py
```

### Step 5: Generate Seven-Day Solar Forecast

```bash
python src/seven_day_forecast.py
```

### Step 6: Perform Residual Analysis

```bash
python src/residual_analysis.py
```

## 12. Batch Deployment and 10-Sample Evaluation

The selected version 5 Linear Regression model is deployed using a Python batch deployment script.

The deployment script evaluates 10 samples selected from the held-out test dataset.

It generates:

- Actual solar generation values
- Predicted solar generation values
- Residual errors
- Absolute prediction errors

### Deployment Script

`src/deploy_batch.py`

### Execution Command

```bash
python src/deploy_batch.py
```

### Deployment Output Files

- `output/deployment_10_sample_predictions.csv`
- `output/deployment_execution_output.txt`

### Deployment Evaluation Results

| Metric | Result |
|---|---:|
| MAE | 0.0094 kWh |
| RMSE | 0.0110 kWh |
| R² | 0.9997 |

**Deployment Status:** The batch deployment script executed successfully and generated predictions for all 10 selected held-out test samples.

These 10 samples are a subset of the held-out test dataset, not a separate independent real-world dataset. Their metrics are separate from the official full test-set evaluation.

## 13. Limitations

- The available dataset contains only 90 days of hourly observations.
- Low test error on this dataset does not guarantee equivalent real-world accuracy.
- Additional historical data and independent real-world validation are required.
- Live weather forecasts depend on external API availability.
- Weather forecast accuracy can affect solar generation predictions.
- Automated operating-system scheduling and production REST API deployment are not claimed as completed.
- Model performance should be monitored and evaluated as new real-world data becomes available.

## 14. Future Improvements

- Collect more historical weather and solar generation data.
- Validate the model using independent real-world observations.
- Compare additional regression and ensemble models.
- Monitor model performance and prediction errors over time.
- Implement automated daily scheduling.
- Develop a REST API for integrating predictions with other applications.
- Improve forecasting using additional weather and solar-related features.

## 15. Project Status

The GreenGrid Energy project includes:

- Daily weather data preparation
- Chronological training, validation, and test splitting
- Regression model comparison and selection
- Versioned model artifacts and metadata
- Held-out test evaluation
- Residual analysis
- Live weather integration using Open-Meteo
- Daily solar prediction
- Seven-day solar forecasting
- Forecast CSV and visualization
- Batch deployment using Python
- 10-sample held-out test evaluation
- Deployment execution evidence
- Project documentation and setup instructions

**Final Model:** Linear Regression (Version 5)

**Official Held-Out Test MAE:** 0.0131 kWh

**Required MAE Threshold:** 0.5 kWh

**Deployment:** Successfully executed batch prediction for 10 held-out test samples.

The project meets the specified test MAE acceptance threshold on the available dataset. Further real-world validation and production improvements are recommended before operational deployment.