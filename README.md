# Bike Rental Demand Intelligence

An interactive bike-sharing demand estimator built with **Streamlit**, **Plotly** and a saved **Random Forest regression model**. The application brings together historical demand exploration, scenario-based prediction and model transparency in one interface.

## What the application does

- **Overview:** summarizes the historical dataset and highlights hourly, seasonal and weather-related demand patterns.
- **Demand forecast:** estimates hourly rentals from a selected date, hour, season, weather and day context.
- **Explore data:** filters the historical observations and displays hourly, monthly, daily and weather-based trends.
- **Model insights:** reports the notebook's held-out model metrics and displays feature importance from the deployed estimator.
- **Weather scenario comparison:** compares estimates across the four weather categories while holding the other inputs constant.

The interface uses the project's saved model and encoder. It does not call external data or weather APIs.

## Project facts

| Item | Value |
|---|---|
| Historical observations | 17,379 hourly records |
| Original dataset attributes | 17 |
| Historical coverage | 1 January 2011 – 31 December 2012 |
| Prediction target | `cnt` — total hourly rentals |
| Model target during training | `cnt_log = log1p(cnt)` |
| Final model input | 36 engineered and encoded features |
| Deployed estimator | Tuned Random Forest Regressor |
| Matching categorical encoder | OneHotEncoder |

## Screens / navigation

1. **Overview** — historical demand signals and summary indicators.
2. **Demand forecast** — scenario inputs and estimated rentals.
3. **Explore data** — interactive analysis of the supplied historical dataset.
4. **Model insights** — baseline/tuned model comparison and deployed-model feature importance.

## Repository structure

```text
Bike_Rental_Demand_App/
├── app.py
├── requirements.txt
├── requirements-dev.txt
├── README.md
├── MODEL_CARD.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── assets/
│   └── bike-mark.svg
├── data/
│   └── Dataset.csv
├── models/
│   ├── bike_rental_model.joblib
│   └── bike_rental_encoder.joblib
├── notebooks/
│   └── Bike_Rental_Project.ipynb
├── src/
│   ├── __init__.py
│   ├── data.py
│   └── model_service.py
└── tests/
    └── test_model_service.py
```

## Run locally

### 1. Install Python

Use Python 3.11 or 3.12. The saved model artifact is packaged for the scikit-learn version pinned in `requirements.txt`.

### 2. Open a terminal in the project folder

```bash
cd Bike_Rental_Demand_App
```

### 3. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Start the app

```bash
streamlit run app.py
```

Streamlit will print a local URL in the terminal. Open that address in your browser.

## Important input notes

- The saved estimator was trained on data from **2011 and 2012**. The date selector is restricted to that historical period.
- Temperature, feels-like temperature, humidity and windspeed are **normalized dataset inputs on a 0–1 scale**. They are not physical-unit readings.
- The date determines year, month, day, weekday and week-of-year features. Holiday and working-day categories are supplied separately.
- Season options preserve the source category `springer`; the UI labels it as Spring while retaining the original encoder value.

## Model evaluation and deployment note

The notebook's final held-out comparison ranks the **baseline Random Forest** marginally ahead of the tuned Random Forest. The application artifact is the **tuned Random Forest**, because the deployment workflow saves `rf_grid.best_estimator_`. The Model Insights page clearly distinguishes the two. Detailed values and caveats are in [MODEL_CARD.md](MODEL_CARD.md).

## Testing

Install the optional development dependencies:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## Publish to GitHub

1. Create an empty repository on GitHub.
2. Extract this project folder and open a terminal inside it.
3. Initialize and push the repository:

```bash
git init
git add .
git commit -m "Build bike rental demand intelligence app"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

The model files are included as compressed Joblib artifacts so the repository remains practical to clone. Keep the model and encoder files in `models/`; the app expects those paths.

## Technical stack

- Python
- Streamlit
- Pandas and NumPy
- Plotly
- scikit-learn Random Forest Regressor
- Joblib
