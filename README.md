# GreenGrid Energy – Solar Energy Forecasting

## Project Overview

This project aims to predict next-day solar energy generation using weather data and machine learning techniques.

## Technologies Used

- Python 3.11
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- VS Code

## Datasets

Three datasets were provided through the project portal:

1. `greengrid_weather_solar.csv`
2. `greengrid_daily_summary.csv`
3. `greengrid_energy_predictions.csv`

The daily summary dataset was selected for the initial forecasting model.

## Data Preprocessing

- Checked missing values.
- Checked duplicate dates.
- Converted dates into datetime format.
- Sorted records by date.
- Created a next-day solar energy target.
- Saved the cleaned dataset.

## Baseline Model

A Linear Regression model was trained using weather features.

### Baseline Results

| Metric | Result |
|---|---:|
| MAE | 0.606 kWh |
| MSE | 0.466 |
| RMSE | 0.683 kWh |
| R² Score | -0.027 |

The initial baseline model has not yet achieved the required MAE of 0.5 kWh or less. Further model improvement is required.

## Output Files

- `cleaned_daily_forecasting.csv`
- `baseline_predictions.csv`
- `baseline_comparison.png`

## Project Status

Week 1: Dataset preparation and baseline model completed.

Further model improvement, seven-day forecasting, and daily automation are planned for the upcoming weeks.