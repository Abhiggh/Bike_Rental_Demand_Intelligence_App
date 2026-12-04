from datetime import date
from pathlib import Path

from src.model_service import BikeDemandPredictor, RentalConditions

ROOT = Path(__file__).resolve().parents[1]


def make_predictor() -> BikeDemandPredictor:
    return BikeDemandPredictor(
        ROOT / "models" / "bike_rental_model.joblib",
        ROOT / "models" / "bike_rental_encoder.joblib",
    )


def sample_conditions() -> RentalConditions:
    return RentalConditions(
        selected_date=date(2011, 1, 1),
        hour=0,
        season="springer",
        holiday="No",
        workingday="No work",
        weathersit="Clear",
        temp=0.24,
        atemp=0.2879,
        hum=0.81,
        windspeed=0.0,
    )


def test_feature_builder_matches_expected_shape_and_training_year() -> None:
    predictor = make_predictor()
    features = predictor.build_features(sample_conditions())
    assert features.shape == (1, 36)
    assert features["yr"].iloc[0] == 2011
    assert features["time_of_day_Night"].iloc[0] == 1


def test_prediction_is_non_negative_integer() -> None:
    prediction = make_predictor().predict(sample_conditions())
    assert isinstance(prediction, int)
    assert prediction >= 0


def test_weather_scenarios_include_all_categories() -> None:
    scenarios = make_predictor().compare_weather_scenarios(sample_conditions())
    assert scenarios["Weather situation"].tolist() == ["Clear", "Mist", "Light Snow", "Heavy Rain"]
    assert (scenarios["Estimated rentals"] >= 0).all()
