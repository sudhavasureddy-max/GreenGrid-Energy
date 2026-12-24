# GreenGrid Energy – Solar Energy Forecasting

## Project Overview

GreenGrid Energy is a solar energy forecasting project that uses weather and solar generation data to predict next-day solar energy output in kWh.

The project uses machine learning regression models to study the relationship between weather conditions and solar energy generation.

**Project Domain:** Artificial Intelligence and Machine Learning  
**Project Duration:** 4 Weeks  
**Level:** Beginner  
**Location:** Hyderabad, India

## Project Objectives

- Prepare and clean weather and solar energy datasets.
- Analyze weather conditions and solar energy generation.
- Build machine learning regression models.
- Predict next-day solar energy output.
- Evaluate models using MAE, RMSE and R² score.
- Develop a daily prediction script.
- Generate a preliminary seven-point prediction visualization.
- Work towards the required MAE of 0.5 kWh or lower.

## Technologies Used

- Python 3.11
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- VS Code

## Project Structure

```text
GreenGrid-Energy/
│
├── data/
│   ├── greengrid_weather_solar.csv
│   ├── greengrid_daily_summary.csv
│   └── greengrid_energy_predictions.csv
│
├── notebooks/
│
├── output/
│   ├── cleaned_daily_forecasting.csv
│   ├── weather_daily_forecasting.csv
│   ├── weather_model_results.csv
│   ├── best_weather_model.pkl
│   ├── weather_residual_analysis.png
│   ├── weather_experiment_log.csv
│   ├── daily_prediction.csv
│   ├── seven_day_forecast.png
│   ├── cleaned_energy_predictions.csv
│   ├── energy_predictions_model.pkl
│   ├── experiment_log_predictions.csv
│   └── predictions_residual_analysis.png
│
├── src/
│   ├── data_inventory.py
│   ├── data_cleaning.py
│   ├── baseline_model.py
│   ├── model_evaluation.py
│   ├── visualize_results.py
│   ├── inspect_predictions.py
│   ├── model_comparison.py
│   ├── save_best_model.py
│   ├── residual_analysis.py
│   ├── create_experiment_log.py
│   ├── prepare_predictions_data.py
│   ├── train_predictions_model.py
│   ├── log_predictions_experiment.py
│   ├── predictions_residual_analysis.py
│   ├── save_predictions_model.py
│   ├── test_saved_predictions_model.py
│   ├── prepare_weather_daily_data.py
│   ├── train_weather_models.py
│   ├── save_weather_model.py
│   ├── test_weather_model.py
│   ├── weather_residual_analysis.py
│   ├── log_weather_experiments.py
│   ├── daily_prediction.py
│   └── seven_day_forecast.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

# Week 1 – Dataset Preparation and Baseline Model

## 1. Work Completed

- Reviewed the project requirements.
- Inspected the three provided datasets.
- Checked dataset shapes, column names, missing values and duplicate records.
- Cleaned and prepared the daily solar energy dataset.
- Converted date columns into datetime format.
- Sorted records chronologically.
- Created a next-day solar energy prediction target.
- Performed initial data analysis.
- Built a baseline Linear Regression model.
- Evaluated the model using MAE, MSE, RMSE and R² score.
- Generated a baseline prediction comparison chart.

## 2. Dataset Preparation

The daily summary dataset contained 90 records and 7 columns.

The dataset included:

- Date
- Average temperature
- Total solar energy
- Peak solar irradiance
- Average cloud cover
- Average wind speed
- CO₂ saved

**Data quality results:**

- Original records: 90
- Missing values: 0
- Duplicate dates: 0
- Prepared forecasting records: 89, after removing the final row without a next-day target.

## 3. Baseline Model

**Model:** Linear Regression

**Features:**
- Average temperature
- Peak solar irradiance
- Average cloud cover
- Average wind speed

**Target:** Next-day solar energy output.

**Train-test split:** 80:20 chronological split.

| Metric | Result |
|---|---:|
| MAE | 0.6059 kWh |
| MSE | 0.4664 |
| RMSE | 0.6829 kWh |
| R² Score | -0.0270 |

**Result:** The baseline model was successfully trained and evaluated. Its MAE was above the required target of 0.5 kWh.

## 4. Week 1 Output

- `output/cleaned_daily_forecasting.csv`
- `output/baseline_comparison.png`

---

# Week 2 – Model Training and Evaluation

## 1. Work Completed

- Inspected and analyzed the provided prediction dataset.
- Cleaned and prepared the prediction records.
- Removed duplicate site and timestamp combinations.
- Prepared hourly weather data into daily records.
- Created a next-day solar energy target.
- Trained and compared multiple regression models.
- Evaluated models using MAE, RMSE and R² score.
- Tested different Decision Tree depths.
- Saved and tested the selected weather model.
- Generated residual analysis charts.
- Created experiment logs.
- Developed a manually runnable daily prediction script.
- Generated a preliminary seven-point prediction chart.

## 2. Weather Dataset Preparation

The hourly weather dataset contained:

- Original records: 2,160
- Number of dates: 90
- Hourly observations: 24 per day
- Missing values: 0
- Duplicate records: 0

Hourly records were grouped into daily records using:

- Average temperature
- Average cloud cover
- Average UV index
- Average solar irradiance
- Total panel output

The resulting forecasting dataset contained 89 records after creating the next-day target and removing the final row without a target.

## 3. Weather Model Comparison

Regression models were trained and evaluated using a chronological 80:20 split.

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 0.6212 | 0.7134 | -0.1172 |
| Ridge Regression | 0.6039 | 0.6788 | -0.0115 |
| Decision Tree (depth 2) | 0.4969 | 0.5933 | 0.2272 |
| Decision Tree (depth 3) | 0.5599 | 0.6486 | 0.0766 |
| Decision Tree (depth 4) | 0.5420 | 0.6273 | 0.1362 |
| Decision Tree (depth 5) | 0.5368 | 0.6195 | 0.1576 |
| Random Forest | 0.6464 | 0.7547 | -0.2502 |

### Best Experimental Weather Model

**Selected model:** Decision Tree Regressor  
**Maximum depth:** 2

| Metric | Result |
|---|---:|
| MAE | 0.4969 kWh |
| RMSE | 0.5933 kWh |
| R² Score | 0.2272 |

**Required MAE:** 0.5 kWh or lower.

**Result:** The Decision Tree model with depth 2 achieved an exploratory MAE of 0.4969 kWh, which is numerically below the required threshold.

**Evaluation limitation:** Different model settings were compared using the same chronological test split. Therefore, the test set was reused during model selection. The result should be treated as exploratory, not as an independent final performance result. A separate untouched validation or future test period is needed for stronger confirmation.

## 4. Additional Experiment – Energy Predictions Dataset

The `greengrid_energy_predictions.csv` dataset was analyzed separately.

- Original records: 700
- Cleaned records: 696
- Duplicate site and timestamp combinations were removed.
- Missing values: 0

Two models were evaluated:

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Dummy Regressor | 193.068 | 221.320 | -0.002 |
| Random Forest | 192.648 | 222.725 | -0.014 |

This experiment was recorded separately because its solar generation target uses a different scale from the daily weather forecasting dataset. Its scores should not be directly compared with the weather model's scores.

## 5. Saved Models and Testing

The following model files were generated:

- `output/best_solar_model.pkl`
- `output/energy_predictions_model.pkl`
- `output/best_weather_model.pkl`

The selected weather model was saved and loaded successfully.

A sample input produced the following prediction:

**Predicted next-day solar generation: 9.423 kWh**

This is a sample model test, not a measured future generation result.

## 6. Residual Analysis

Residual analysis was performed to understand the differences between actual and predicted values.

Generated charts:

- `output/residual_analysis.png`
- `output/predictions_residual_analysis.png`
- `output/weather_residual_analysis.png`

The selected weather model's exploratory test results were:

- MAE: 0.4969 kWh
- RMSE: 0.5933
- R² Score: 0.2272
- Mean Residual: 0.0138

## 7. Experiment Tracking

Experiments were recorded to compare model performance, input features and settings.

Generated experiment logs:

- `output/experiment_log.csv`
- `output/experiment_log_predictions.csv`
- `output/weather_experiment_log.csv`

The weather experiment log includes comparisons of Linear Regression, Ridge Regression, Decision Tree models with different depths and Random Forest.

## 8. Daily Prediction

A daily prediction script was developed.

**Script:** `src/daily_prediction.py`

The script successfully:

- Loaded the saved Decision Tree model.
- Read the latest available historical weather record.
- Generated a next-day prediction.
- Saved the prediction to `output/daily_prediction.csv`.

Latest recorded sample output:

**Predicted next-day solar generation: 8.985 kWh**

The script currently runs manually using the available historical dataset. It does not yet fetch live weather from an API or run on an automatic schedule.

## 9. Preliminary Seven-Point Prediction

**Script:** `src/seven_day_forecast.py`

**Generated chart:** `output/seven_day_forecast.png`

The script successfully generated seven predictions using the latest seven historical records.

**Important limitation:** These are predictions for historical weather records. They are not a genuine future seven-day forecast based on future weather information.

---

# Challenges and Limitations

- The available weather dataset contains only 90 days of historical records.
- The best exploratory weather model achieved an MAE of 0.4969 kWh, but the test set was reused during model selection.
- An independent evaluation is still needed to confirm the MAE acceptance criterion.
- The current daily prediction script does not fetch live weather data.
- Future weather forecast features are not yet integrated.
- Automatic daily scheduling and complete end-to-end automation are still pending.
- The seven-point chart uses historical weather records rather than genuine future weather data.

# Remaining Work – Weeks 3 and 4

## Week 3 – Model Improvement and Evaluation

- Investigate ways to improve model performance.
- Test suitable regression algorithms and parameters.
- Create a separate validation approach and avoid using the final test set for tuning.
- Evaluate the model on independent data when available.
- Generate a genuine seven-day forecast using future weather information.

## Week 4 – Automation and Final Delivery

- Integrate the OpenWeatherMap API.
- Fetch weather information automatically.
- Develop and test the daily prediction workflow.
- Configure daily scheduling.
- Complete project documentation.
- Prepare final project results and evidence.

---

# How to Run the Project

## 1. Clone the Repository

```bash
git clone https://github.com/sudhavasureddy-max/GreenGrid-Energy.git
```

## 2. Open the Project Folder

```bash
cd GreenGrid-Energy
```

## 3. Create a Virtual Environment

```bash
py -3.11 -m venv .venv
```

## 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

## 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

## 6. Prepare the Weather Dataset

```bash
python src/prepare_weather_daily_data.py
```

## 7. Run the Weather Model Comparison

```bash
python src/train_weather_models.py
```

## 8. Save the Selected Weather Model

```bash
python src/save_weather_model.py
```

## 9. Run the Daily Prediction

```bash
python src/daily_prediction.py
```

## 10. Generate the Preliminary Seven-Point Chart

```bash
python src/seven_day_forecast.py
```

---

# Conclusion

During Weeks 1 and 2, the GreenGrid Energy project progressed through dataset inspection, data cleaning, feature preparation, baseline model development, model comparison, evaluation, experiment tracking and preliminary prediction scripting.

The best experimental weather model is a Decision Tree Regressor with maximum depth 2, achieving an MAE of 0.4969 kWh, RMSE of 0.5933 and R² score of 0.2272 on the reused chronological test split.

Further independent validation, live weather API integration, genuine future weather forecasting and automatic daily execution are still required to complete the project's acceptance criteria.

The project will continue with model optimization, deployment and final documentation in Weeks 3 and 4.