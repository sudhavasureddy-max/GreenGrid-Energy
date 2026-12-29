# GreenGrid Energy – 10-Minute Project Presentation

## 1. Introduction (1 minute)

Good morning everyone.

My project title is GreenGrid Energy – Solar Energy Forecasting Using Machine Learning.

GreenGrid Energy is a CleanTech project based in Hyderabad.

The main objective is to predict next-day solar energy generation using weather information.

This helps understand how weather conditions affect solar power generation.

## 2. Problem Statement (1 minute)

Solar energy generation depends on weather conditions.

On sunny days, solar panels can generate more electricity. On cloudy days, generation may decrease.

Our goal is to build a Machine Learning model that predicts the next day's solar energy generation in kilowatt-hours.

## 3. Dataset and Data Preprocessing (2 minutes)

I used the provided GreenGrid Energy weather and solar dataset.

The important input features are:

- Temperature
- Cloud cover
- UV index
- Solar irradiance

The target variable is solar energy generation in kWh.

I used Python and Pandas to load and prepare the dataset.

I also used a chronological training, validation and test split to evaluate the models.

## 4. Machine Learning Models (2 minutes)

I experimented with four regression algorithms:

1. Linear Regression
2. Ridge Regression
3. Decision Tree Regression
4. Random Forest Regression

I compared the models using Mean Absolute Error.

After evaluation, I selected Linear Regression as the final model, version v5