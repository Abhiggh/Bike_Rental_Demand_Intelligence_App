# Model card

## Intended use

Estimate hourly bike-rental demand for a user-specified historical scenario within the model's training period (1 January 2011 through 31 December 2012).

## Data

- 17,379 hourly observations
- 17 original attributes
- Target: `cnt` (total rentals)
- Modeling target: `cnt_log = log1p(cnt)`
- Numeric missing values: median imputation
- Categorical missing values: mode imputation
- `?` values were treated as missing markers

## Feature preparation

The training notebook creates calendar, weekend, rush-hour, time-of-day, cyclical time, temperature-difference and comfort-index features. Categorical features are one-hot encoded. The final model input contains 36 features.

To prevent target leakage, `cnt`, `casual` and `registered` are excluded from the predictors. The identifier `instant` is also removed.

## Model

The deployed artifact is a tuned `RandomForestRegressor`. The encoder is the matching fitted `OneHotEncoder` artifact.

The estimator predicts on the log-transformed target. The application converts the result to the original rental-count scale using `expm1` and clips negative values to zero before displaying a rounded bike count.

## Notebook evaluation

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Random Forest (Baseline) | 41.37 | 24.50 | 0.9459 |
| Random Forest (Tuned) | 41.43 | 24.57 | 0.9458 |
| Gradient Boosting (Baseline) | 41.91 | 25.51 | 0.9445 |
| Decision Tree (Tuned) | 52.97 | 31.43 | 0.9114 |
| Gradient Boosting (Tuned) | 59.13 | 37.05 | 0.8896 |
| Decision Tree (Baseline) | 62.55 | 39.10 | 0.8765 |

The baseline Random Forest is marginally the best model in the notebook's final comparison. The deployed artifact is nevertheless the tuned Random Forest because the deployment code saves `rf_grid.best_estimator_`. The app labels these results separately rather than presenting them as the same estimator.

## Limitations

- Training data covers 2011–2012 only; the app restricts the selected date to that period.
- Weather inputs are normalized values from 0 to 1, not Celsius, percentage humidity, or physical wind-speed units.
- Holiday and working-day status are entered by the user.
- There is no live weather connection, real-time availability feed, or external API.
