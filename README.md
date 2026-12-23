# GreenGrid Energy – Solar Energy Forecasting

## Project Overview

This project focuses on predicting next-day solar energy generation using weather data and machine learning techniques. The goal is to build a model that predicts solar panel output in kilowatt-hours (kWh) based on weather conditions.

## Technologies Used

- Python 3.11
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Visual Studio Code

## Datasets

Three datasets were provided through the project portal:

1. `greengrid_weather_solar.csv`
2. `greengrid_daily_summary.csv`
3. `greengrid_energy_predictions.csv`

All three datasets were inspected. The `greengrid_daily_summary.csv` dataset was selected for the initial forecasting model because it contains daily weather information and total solar energy generation.

## Data Preprocessing

The following preprocessing steps were completed:

- Checked for missing values.
- Checked for duplicate records.
- Converted the date column into datetime format.
- Sorted the records by date.
- Created a target column to predict the next day's solar energy generation.
- Saved the cleaned dataset for model training.

## Baseline Model

A Linear Regression model was developed using weather-related features to predict next-day solar energy generation.

### Baseline Results

| Metric | Result |
|---|---:|
| MAE | 0.606 kWh |
| MSE | 0.466 |
| RMSE | 0.683 kWh |
| R² Score | -0.027 |

The baseline model achieved an MAE of 0.606 kWh. This is slightly higher than the required target of 0.5 kWh or less. Further model improvement is needed to meet the project requirement.

## Output Files

The following output files were generated:

- `cleaned_daily_forecasting.csv`
- `baseline_predictions.csv`
- `baseline_comparison.png`

## Acceptance Criteria Mapping

| Acceptance Criteria | Planned Week | Evidence / Current Status |
|---|---|---|
| Achieve MAE of 0.5 kWh or less on the test dataset | Week 2–3 | Current baseline MAE is 0.606 kWh. Further improvement is required. |
| Develop an automated daily script that runs without errors | Week 4 | Planned; not implemented yet. |
| Generate a 7-day solar energy forecast plot | Week 3 | Planned; not generated yet. |
| Provide a README with project setup instructions | Week 1 and Week 4 | README created. Setup instructions still need to be added and verified. |

## Future Work

The following tasks are planned for the upcoming weeks:

- Improve the model to achieve an MAE of 0.5 kWh or less.
- Develop an automated script to collect weather data and generate daily predictions.
- Generate a 7-day solar energy forecast plot.
- Add and verify the project setup instructions in the README file.

## Week 1 Completion Summary

During Week 1, the following tasks were completed:

- Inspected all three datasets provided through the project portal.
- Checked the datasets for missing values and duplicate records.
- Cleaned and preprocessed the daily summary dataset.
- Created a next-day solar energy prediction target.
- Developed a baseline Linear Regression model.
- Evaluated the model using MAE, MSE, RMSE, and R² score.
- Generated an actual-versus-predicted solar energy comparison plot.

**Week 1 Status:** Dataset inspection, preprocessing, and baseline model development have been completed. Model improvement, 7-day forecasting, and daily automation are planned for the upcoming weeks.