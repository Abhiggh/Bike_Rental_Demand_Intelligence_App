<div align="center">
  <img src="assets/bike-mark.svg" alt="Bike Rental Demand Intelligence mark" width="76" />
  <h1>Bike Rental Demand Intelligence</h1>
  <p><strong>Explore historical demand. Understand usage patterns. Estimate hourly rentals.</strong></p>
  <p>
    <img alt="Python" src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white" />
    <img alt="Streamlit" src="https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white" />
    <img alt="Machine Learning" src="https://img.shields.io/badge/ML-Random%20Forest-2E6F57" />
    <img alt="Visualization" src="https://img.shields.io/badge/Charts-Plotly-3F4F75" />
  </p>
</div>

---

## Overview

**Bike Rental Demand Intelligence** is an interactive analytics and machine-learning application for exploring hourly bike-sharing demand and estimating rental counts for a selected historical scenario.

The project brings together data preparation, exploratory analysis, feature engineering, regression-model evaluation and a Streamlit interface. Users can inspect historical demand patterns, adjust date and weather conditions, and generate an estimate from the saved Random Forest model.

> **Scope:** This is a historical scenario estimator built from 2011–2012 data. It is not a live fleet-management system and does not use live weather feeds or external data APIs.

## What you can do

| Area | Capabilities |
|---|---|
| **Overview** | Review dataset indicators and key hourly, seasonal and weather-related demand patterns. |
| **Demand forecast** | Enter a historical date, hour, season, calendar status and normalized weather values to estimate hourly rentals. |
| **Explore data** | Filter the historical records and inspect daily, monthly, hourly and weather-based patterns. |
| **Model insights** | Review model evaluation results and the feature importance of the estimator used by the application. |
| **Weather comparison** | Compare four weather scenarios while keeping the other entered conditions unchanged. |

## Project snapshot

| Detail | Project information |
|---|---|
| Historical observations | **17,379 hourly records** |
| Original attributes | **17** |
| Data coverage | **1 January 2011 – 31 December 2012** |
| Prediction target | `cnt` — total rentals in an hour |
| Training target | `cnt_log = log1p(cnt)` |
| Final model inputs | **36 engineered and encoded features** |
| Deployed estimator | Tuned `RandomForestRegressor` |
| Categorical encoder | Fitted `OneHotEncoder` |
| Application | Streamlit |

## How it works

```mermaid
flowchart LR
    A[Hourly bike rental data] --> B[Data cleaning]
    B --> C[Exploratory analysis]
    C --> D[Feature engineering]
    D --> E[Categorical encoding]
    E --> F[Model training and evaluation]
    F --> G[Saved Random Forest and encoder]
    G --> H[Streamlit application]
    H --> I[Estimated hourly rentals]
```

### 1. Data preparation

- Treat the source value `?` as a missing-value marker.
- Parse the date field and convert numeric columns to numeric types.
- Fill missing numeric values with the median and missing categorical values with the mode, following the project workflow.
- Check for duplicate and inconsistent records before analysis and modeling.

### 2. Exploratory data analysis

The analysis examines rental distributions and demand patterns across:

- Seasons, months and hours of the day.
- Weather situations and working-day status.
- Temperature, feels-like temperature, humidity and windspeed.
- Casual and registered customer groups.
- Daily rental trends and correlations between numerical variables.

### 3. Feature engineering

The modeling workflow derives additional information from the original fields, including:

- Calendar features: `day`, `weekofyear` and `is_weekend`.
- Demand timing: `rush_hour` and `time_of_day`.
- Cyclical encodings: sine and cosine representations for hour, month and weekday.
- Weather features: `temp_difference` and `comfort_index`.

Categorical features are transformed with the fitted `OneHotEncoder`. The final input matrix contains 36 features in the order expected by the saved estimator.

### 4. Leakage prevention

The target is `cnt_log`. The identifier `instant` is excluded from model inputs. The columns `cnt`, `casual` and `registered` are also excluded from the predictors because they directly reveal the total rental count or its components.

## Model evaluation

Three regression algorithms were evaluated: Decision Tree, Random Forest and Gradient Boosting. The notebook uses an 80/20 train-test split: **13,903 training rows** and **3,476 test rows**. Predictions are converted back from the log scale before calculating the evaluation metrics.

| Model | RMSE ↓ | MAE ↓ | R² ↑ |
|---|---:|---:|---:|
| **Random Forest (Baseline)** | **41.37** | **24.50** | **0.9459** |
| Random Forest (Tuned) | 41.43 | 24.57 | 0.9458 |
| Gradient Boosting (Baseline) | 41.91 | 25.51 | 0.9445 |
| Decision Tree (Tuned) | 52.97 | 31.43 | 0.9114 |
| Gradient Boosting (Tuned) | 59.13 | 37.05 | 0.8896 |
| Decision Tree (Baseline) | 62.55 | 39.10 | 0.8765 |

**How to interpret this comparison:** the baseline Random Forest achieved the strongest held-out metrics in the notebook's final comparison. The application nevertheless loads the **tuned Random Forest** because that is the estimator saved by the deployment workflow. The app and model card keep these two facts distinct.

### What influences the deployed model?

The saved Random Forest's feature-importance ranking places **hour of day (`hr`)** first, followed by its cyclical representations (`hr_cos` and `hr_sin`), temperature and the derived comfort index. Feature importance describes how the fitted model uses inputs; it does not establish that a feature causes rental demand to change.

## Run locally

### Requirements

- Python **3.11 or 3.12** is recommended.
- A terminal and a browser.
- The dataset, model and encoder files included in this repository.

The serialized estimator was created with **scikit-learn 1.7.2**. Use the pinned version in `requirements.txt` when loading the saved model artifact.

### Windows (PowerShell)

```powershell
# 1. Move into the project directory
cd Bike_Rental_Demand_App

# 2. Create a virtual environment
py -3.12 -m venv .venv

# 3. Activate it
.\.venv\Scripts\Activate.ps1

# 4. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 5. Launch the application
streamlit run app.py
```

### macOS / Linux

```bash
cd Bike_Rental_Demand_App
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local address in the terminal (usually `http://localhost:8501`). Open it in your browser.

## Using the demand forecast

1. Open **Demand forecast** in the app.
2. Select a date within the supported historical period.
3. Choose the hour, season, holiday status, working-day status and weather situation.
4. Enter temperature, feels-like temperature, humidity and windspeed using the dataset's normalized **0–1 scale**.
5. Run the prediction to view the estimated number of rentals for that hour.

The application recreates the engineered features, applies the saved encoder, aligns the columns to the trained model and converts the log-scale prediction back to a rental count.

## Tests

Install the development dependencies and run the model-service tests:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The repository's current test suite contains checks for feature construction and prediction behavior.

## Repository structure

```text
Bike_Rental_Demand_App/
├── app.py                         # Streamlit application and pages
├── README.md                      # Project documentation
├── MODEL_CARD.md                  # Model scope, metrics and limitations
├── requirements.txt               # Runtime dependencies
├── requirements-dev.txt           # Test dependencies
├── pytest.ini                     # Pytest configuration
├── .gitignore
│
├── .streamlit/
│   └── config.toml                # Streamlit theme/configuration
│
├── assets/
│   └── bike-mark.svg              # Application mark
│
├── data/
│   └── Dataset.csv                # Historical hourly data
│
├── models/
│   ├── bike_rental_model.joblib   # Saved tuned Random Forest
│   └── bike_rental_encoder.joblib # Fitted categorical encoder
│
├── notebooks/
│   └── Bike_Rental_Project.ipynb  # Analysis and modeling workflow
│
├── src/
│   ├── data.py                    # Dataset loading and cleaning
│   └── model_service.py           # Feature construction and inference
│
└── tests/
    └── test_model_service.py      # Automated tests
```

## Important assumptions and limitations

- **Historical date range:** the model was trained on 2011–2012 data. The application restricts date selection to that period; estimates for later years are outside the training scope.
- **Normalized weather inputs:** temperature, feels-like temperature, humidity and windspeed are entered on a normalized 0–1 scale. They are not Celsius, physical wind-speed units or percentage humidity readings.
- **Calendar status:** holiday and working-day labels are user inputs; the app does not look up a live holiday calendar.
- **No live integrations:** the application does not connect to live weather services, bike-station availability feeds or third-party APIs.
- **Estimate, not observation:** predicted rentals are model estimates and should not be treated as observed counts or guaranteed fleet requirements.
- **Interpretation:** correlation and feature importance are descriptive/model diagnostics, not evidence of causation.

For further details about intended use, model evaluation and limitations, see [`MODEL_CARD.md`](MODEL_CARD.md).

## Publish to GitHub

1. Create an empty repository on GitHub.
2. Extract or copy this project folder and open a terminal inside it.
3. Initialize Git and push the project:

```bash
git init
git add .
git commit -m "Add bike rental demand intelligence app"
git branch -M main
git remote add origin https://github.com/<YOUR-USERNAME>/<YOUR-REPOSITORY>.git
git push -u origin main
```

Keep the files in `models/` together. The application expects the model and encoder at those paths. Do not commit `.venv/`, secrets, or local cache files; the included `.gitignore` excludes them.

## Technology stack

- **Python** — application and model-service logic
- **Streamlit** — interactive web application
- **Pandas & NumPy** — data preparation and feature construction
- **Plotly** — interactive charts
- **scikit-learn** — regression models and categorical encoding
- **Joblib** — model and encoder persistence
- **Matplotlib & Seaborn** — notebook analysis and visualization

---

<div align="center">
  <sub>Built as an end-to-end data analytics and machine-learning project.</sub>
</div>
