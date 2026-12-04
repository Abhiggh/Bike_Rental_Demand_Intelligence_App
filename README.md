<div align="center">
  <img src="assets/readme-hero.svg" alt="Bike Rental Demand Intelligence" width="100%" />
  <br/><br/>
  <a href="#overview"><img src="https://img.shields.io/badge/Project-Machine%20Learning-145b50?style=flat-square" alt="Machine Learning Project"/></a>
  <a href="#application"><img src="https://img.shields.io/badge/Interface-Streamlit-ff4b4b?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit"/></a>
  <a href="#model-performance"><img src="https://img.shields.io/badge/Model-Random%20Forest-287a67?style=flat-square" alt="Random Forest"/></a>
  <a href="#run-locally"><img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python"/></a>
</div>

<br/>

> **An end-to-end bike-sharing demand analytics application** — combining historical data exploration, feature engineering, regression modelling and interactive hourly demand estimation.

---

## Overview

Bike rental demand changes throughout the day and across seasons. Weather conditions, temperature, humidity and working-day patterns also influence how many bikes are rented.

**Bike Rental Demand Intelligence** turns historical hourly rental records into an interactive workflow for understanding these patterns and estimating demand for a selected historical scenario.

The application is built with **Streamlit** and uses a saved, tuned **Random Forest Regressor** with its matching categorical encoder.

> **Scope:** the model was trained on observations from 2011–2012. It estimates demand for scenarios within that historical period; it is not a live forecast or a real-time fleet availability system.

## At a glance

|  |  |
|---|---|
| **17,379** hourly observations | **17** original attributes |
| **2011–2012** historical coverage | **36** final model features |
| **Random Forest** deployed estimator | **0.9458** deployed-model R² |

## Application

The Streamlit interface is organised into four focused areas:

| Section | What it provides |
|---|---|
| **Overview** | Dataset summary, key metrics and an at-a-glance view of historical demand. |
| **Demand forecast** | Inputs for date, hour, season, calendar status and weather conditions, followed by an hourly rental estimate. |
| **Explore data** | Filters and interactive views for hourly, monthly, daily and weather-based rental patterns. |
| **Model insights** | Held-out evaluation metrics, model comparisons and feature importance for the deployed estimator. |

The forecast page also compares the four supported weather categories while keeping the other selected inputs unchanged.

## What the data shows

The charts below are generated from the cleaned project dataset. They illustrate **average rentals per hour**, rather than total daily or monthly volume.

<table>
  <tr>
    <td width="50%">
      <img src="assets/readme-season-demand.png" alt="Average hourly rentals by season" width="100%"/>
    </td>
    <td width="50%">
      <img src="assets/readme-monthly-demand.png" alt="Average hourly rentals by month" width="100%"/>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="assets/readme-hourly-demand.png" alt="Average hourly rentals by time of day" width="100%"/>
    </td>
    <td width="50%">
      <img src="assets/readme-feature-importance.png" alt="Top feature importances in the deployed Random Forest" width="100%"/>
    </td>
  </tr>
</table>

A few observations from the dataset:

- **Season:** fall has the highest average hourly rental count; springer has the lowest.
- **Month:** demand is highest on average in September and June.
- **Hour:** the strongest average demand occurs at 17:00, followed by 18:00 and 08:00.
- **Weather:** clear conditions have higher average rentals than mist, light snow or heavy rain.
- **Model drivers:** hour of day is the most influential feature in the deployed Random Forest. Feature importance describes model behaviour; it does not establish causation.

## Data and modelling workflow

```mermaid
flowchart TD
    A["Hourly bike-sharing dataset"] --> B["Data validation and cleaning"]
    B --> C["Exploratory data analysis"]
    C --> D["Feature engineering"]
    D --> E["Categorical encoding"]
    E --> F["Train and evaluate regressors"]
    F --> G["Save tuned Random Forest + encoder"]
    G --> H["Streamlit prediction application"]
    H --> I["Estimated hourly rentals"]
```

### Dataset

The project uses **17,379 hourly observations** with 17 original attributes. The records span **01 Jan 2011 to 31 Dec 2012**.

| Feature group | Examples |
|---|---|
| Time and calendar | Date, year, month, hour, weekday |
| Season and day type | Season, holiday, working day |
| Weather | Weather situation, temperature, feels-like temperature, humidity, windspeed |
| User information | Casual and registered users |
| Prediction target | `cnt` — total rentals in the hour |

### Preparation and feature engineering

1. The source marker `?` is treated as missing data.
2. The date column is parsed into datetime values and numeric columns are converted to numeric types.
3. Missing numeric values are filled with the median; missing categorical values are filled with the mode.
4. Additional calendar features are created, including `day`, `weekofyear` and `is_weekend`.
5. Demand-timing features include `rush_hour` and `time_of_day`.
6. Hour, month and weekday are represented using sine/cosine cyclical features.
7. Weather-derived features include `temp_difference` and `comfort_index`.
8. Categorical features are transformed with the fitted `OneHotEncoder`, producing a final matrix of **36 model inputs**.

### Leakage prevention

The modelling target is `cnt_log = log1p(cnt)`. The identifier `instant` is not used as a predictor. The columns `cnt`, `casual` and `registered` are excluded from model inputs because they disclose the target or its components.

## Model performance

Three regression algorithms were compared on an **80/20 train-test split**: 13,903 training rows and 3,476 test rows. Predictions were converted back to the original rental-count scale before calculating RMSE, MAE and R².

| Model | RMSE ↓ | MAE ↓ | R² ↑ |
|---|---:|---:|---:|
| **Random Forest — Baseline** | **41.37** | **24.50** | **0.9459** |
| Random Forest — Tuned | 41.43 | 24.57 | 0.9458 |
| Gradient Boosting — Baseline | 41.91 | 25.51 | 0.9445 |
| Decision Tree — Tuned | 52.97 | 31.43 | 0.9114 |
| Gradient Boosting — Tuned | 59.13 | 37.05 | 0.8896 |
| Decision Tree — Baseline | 62.55 | 39.10 | 0.8765 |

**Model selection and deployment are intentionally distinguished:** the baseline Random Forest has the strongest score in the notebook's final held-out comparison. The Streamlit application loads the **tuned Random Forest**, because the deployment workflow saves `rf_grid.best_estimator_`. Its held-out metrics are R² = **0.9458**, RMSE = **41.43** and MAE = **24.57**.

The estimator predicts the log-transformed target. The application converts the prediction back to the rental-count scale with `expm1` and displays a non-negative integer estimate.

## Run locally

### Requirements

- Python **3.11 or 3.12** (recommended)
- Git
- The dataset and model artifacts included in this repository

The saved model was serialized with **scikit-learn 1.7.2**. Keep the version pinned as specified in `requirements.txt` when loading the model.

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the application

```bash
streamlit run app.py
```

Streamlit will print a local URL in the terminal (usually `http://localhost:8501`). Open that address in your browser.

## Using the demand estimator

1. Open **Demand forecast** from the sidebar.
2. Choose a date between **1 January 2011 and 31 December 2012**.
3. Select the hour, season, holiday status, working-day status and weather situation.
4. Enter temperature, feels-like temperature, humidity and windspeed using the dataset's **normalized 0–1 scale**.
5. Select **Calculate estimated demand** to see the estimated hourly rental count and the comparison across weather scenarios.

The app recreates the engineered features and one-hot encodings used during model training before passing the 36-column input to the saved estimator.

## Tests

Install the development dependencies and run the automated tests:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The current repository test suite contains **3 tests** covering model-service feature construction and prediction behaviour.

## Project structure

```text
.
├── app.py                         # Streamlit application
├── README.md                      # Project documentation
├── MODEL_CARD.md                  # Intended use, evaluation and limitations
├── requirements.txt               # Runtime dependencies
├── requirements-dev.txt           # Development/test dependencies
├── pytest.ini                     # Pytest configuration
│
├── assets/
│   ├── bike-mark.svg
│   ├── readme-hero.svg
│   ├── readme-season-demand.png
│   ├── readme-monthly-demand.png
│   ├── readme-hourly-demand.png
│   └── readme-feature-importance.png
│
├── data/
│   └── Dataset.csv
│
├── models/
│   ├── bike_rental_model.joblib
│   └── bike_rental_encoder.joblib
│
├── notebooks/
│   └── Bike_Rental_Project.ipynb
│
├── src/
│   ├── data.py
│   └── model_service.py
│
└── tests/
    └── test_model_service.py
```

## Limitations

- **Historical coverage:** the model was trained on 2011–2012 data. Inputs outside this period are not supported.
- **Normalized weather values:** the four weather inputs use the dataset's 0–1 normalized scale, not Celsius, physical windspeed units or percentage humidity.
- **Manual calendar inputs:** holiday and working-day values are selected by the user; the application does not query a live calendar.
- **No live data integrations:** there is no live weather feed, station availability feed or third-party API connection.
- **Prediction uncertainty:** estimates are model outputs, not observed rental counts or guaranteed fleet requirements.
- **Interpretability:** correlation and feature importance are not causal evidence.

For more detail on intended use, training, evaluation and limitations, see [`MODEL_CARD.md`](MODEL_CARD.md).

---

<div align="center">
  <strong>Bike Rental Demand Intelligence</strong><br/>
  <sub>Historical demand analysis · Regression modelling · Interactive prediction</sub>
</div>
