"""Feature construction and inference for the saved Random Forest model."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_FEATURES = [
    "yr", "mnth", "hr", "weekday", "temp", "atemp", "hum", "windspeed",
    "day", "weekofyear", "is_weekend", "rush_hour", "hr_sin", "hr_cos",
    "month_sin", "month_cos", "weekday_sin", "weekday_cos",
    "temp_difference", "comfort_index", "season_fall", "season_springer",
    "season_summer", "season_winter", "holiday_No", "holiday_Yes",
    "workingday_No work", "workingday_Working Day", "weathersit_Clear",
    "weathersit_Heavy Rain", "weathersit_Light Snow", "weathersit_Mist",
    "time_of_day_Afternoon", "time_of_day_Evening", "time_of_day_Morning",
    "time_of_day_Night",
]

CATEGORICAL_FEATURES = ["season", "holiday", "workingday", "weathersit", "time_of_day"]
NUMERICAL_FEATURES = [
    "yr", "mnth", "hr", "weekday", "temp", "atemp", "hum", "windspeed",
    "day", "weekofyear", "is_weekend", "rush_hour", "hr_sin", "hr_cos",
    "month_sin", "month_cos", "weekday_sin", "weekday_cos",
    "temp_difference", "comfort_index",
]

SUPPORTED_START = date(2011, 1, 1)
SUPPORTED_END = date(2012, 12, 31)
WEATHER_OPTIONS = ["Clear", "Mist", "Light Snow", "Heavy Rain"]


@dataclass(frozen=True)
class RentalConditions:
    """User-supplied conditions for a single demand estimate."""

    selected_date: date
    hour: int
    season: str
    holiday: str
    workingday: str
    weathersit: str
    temp: float
    atemp: float
    hum: float
    windspeed: float


class BikeDemandPredictor:
    """Load and run the saved encoder and Random Forest estimator."""

    def __init__(self, model_path: str | Path, encoder_path: str | Path) -> None:
        self.model_path = Path(model_path)
        self.encoder_path = Path(encoder_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model artifact not found: {self.model_path}")
        if not self.encoder_path.exists():
            raise FileNotFoundError(f"Encoder artifact not found: {self.encoder_path}")

        self.model = joblib.load(self.model_path)
        self.encoder = joblib.load(self.encoder_path)

        trained_features = list(getattr(self.model, "feature_names_in_", []))
        if trained_features != MODEL_FEATURES:
            raise ValueError(
                "The saved model feature order does not match the feature builder. "
                "Use the matching model and encoder artifacts from this project."
            )

        encoder_features = list(getattr(self.encoder, "feature_names_in_", []))
        if encoder_features != CATEGORICAL_FEATURES:
            raise ValueError(
                "The encoder's expected categorical columns do not match this app."
            )

    @staticmethod
    def _time_of_day(hour: int) -> str:
        if hour < 6:
            return "Night"
        if hour < 12:
            return "Morning"
        if hour < 17:
            return "Afternoon"
        if hour < 21:
            return "Evening"
        return "Night"

    @staticmethod
    def _validate_conditions(conditions: RentalConditions) -> None:
        if not SUPPORTED_START <= conditions.selected_date <= SUPPORTED_END:
            raise ValueError("Choose a date between 1 Jan 2011 and 31 Dec 2012.")
        if not 0 <= int(conditions.hour) <= 23:
            raise ValueError("Hour must be between 0 and 23.")
        for name in ("temp", "atemp", "hum", "windspeed"):
            value = float(getattr(conditions, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be on the dataset's normalized 0–1 scale.")
        allowed = {
            "season": {"springer", "summer", "fall", "winter"},
            "holiday": {"No", "Yes"},
            "workingday": {"No work", "Working Day"},
            "weathersit": set(WEATHER_OPTIONS),
        }
        for field, options in allowed.items():
            if getattr(conditions, field) not in options:
                raise ValueError(f"Unsupported {field} value: {getattr(conditions, field)}")

    def build_features(self, conditions: RentalConditions) -> pd.DataFrame:
        """Recreate the same 36 columns and order used during model training.

        Important: the training notebook used the original year values 2011 and
        2012 (not 0 and 1). Keeping the raw year is essential for consistency.
        """
        self._validate_conditions(conditions)
        dt = conditions.selected_date
        hour = int(conditions.hour)
        month = dt.month
        weekday = (dt.weekday() + 1) % 7  # Dataset convention: Sunday=0 ... Saturday=6.
        day = dt.day
        weekofyear = dt.isocalendar().week

        numerical = {
            "yr": [dt.year],
            "mnth": [month],
            "hr": [hour],
            "weekday": [weekday],
            "temp": [float(conditions.temp)],
            "atemp": [float(conditions.atemp)],
            "hum": [float(conditions.hum)],
            "windspeed": [float(conditions.windspeed)],
            "day": [day],
            "weekofyear": [weekofyear],
            "is_weekend": [int(weekday in (0, 6))],
            "rush_hour": [int(hour in (7, 8, 9, 17, 18, 19))],
            "hr_sin": [np.sin(2 * np.pi * hour / 24)],
            "hr_cos": [np.cos(2 * np.pi * hour / 24)],
            "month_sin": [np.sin(2 * np.pi * month / 12)],
            "month_cos": [np.cos(2 * np.pi * month / 12)],
            "weekday_sin": [np.sin(2 * np.pi * weekday / 7)],
            "weekday_cos": [np.cos(2 * np.pi * weekday / 7)],
            "temp_difference": [float(conditions.atemp) - float(conditions.temp)],
            "comfort_index": [float(conditions.temp) * (1 - float(conditions.hum))],
        }
        categorical = {
            "season": [conditions.season],
            "holiday": [conditions.holiday],
            "workingday": [conditions.workingday],
            "weathersit": [conditions.weathersit],
            "time_of_day": [self._time_of_day(hour)],
        }

        x_numeric = pd.DataFrame(numerical, columns=NUMERICAL_FEATURES)
        x_categorical = pd.DataFrame(categorical, columns=CATEGORICAL_FEATURES)
        encoded = self.encoder.transform(x_categorical)
        encoded_df = pd.DataFrame(
            encoded,
            columns=self.encoder.get_feature_names_out(CATEGORICAL_FEATURES),
        )
        features = pd.concat([x_numeric, encoded_df], axis=1)
        features = features.reindex(columns=self.model.feature_names_in_, fill_value=0)
        if features.isna().any().any():
            raise ValueError("Feature construction produced missing values.")
        return features

    def predict(self, conditions: RentalConditions) -> int:
        """Return a non-negative integer demand estimate in bike units."""
        features = self.build_features(conditions)
        prediction_log = float(self.model.predict(features)[0])
        prediction = float(np.expm1(prediction_log))
        return max(0, int(np.rint(prediction)))

    def compare_weather_scenarios(self, conditions: RentalConditions) -> pd.DataFrame:
        """Predict demand under each available weather class, holding other inputs fixed."""
        rows = []
        for weather in WEATHER_OPTIONS:
            scenario = RentalConditions(
                selected_date=conditions.selected_date,
                hour=conditions.hour,
                season=conditions.season,
                holiday=conditions.holiday,
                workingday=conditions.workingday,
                weathersit=weather,
                temp=conditions.temp,
                atemp=conditions.atemp,
                hum=conditions.hum,
                windspeed=conditions.windspeed,
            )
            rows.append({"Weather situation": weather, "Estimated rentals": self.predict(scenario)})
        return pd.DataFrame(rows)
