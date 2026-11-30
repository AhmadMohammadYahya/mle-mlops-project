
import pandas as pd
import pytest

from src.preprocess import preprocess


@pytest.fixture
def sample_data():
    """Create sample taxi data containing valid and invalid trips."""

    return pd.DataFrame({
        "lpep_pickup_datetime": pd.to_datetime([
            "2024-01-01 10:00:00",
            "2024-01-01 10:00:00",
            "2024-01-01 10:00:00",
            "2024-01-01 10:00:00",
            "2024-01-01 10:00:00",
        ]),
        "lpep_dropoff_datetime": pd.to_datetime([
            "2024-01-01 10:10:00",  # Valid: 10 minutes
            "2024-01-01 10:00:30",  # Invalid: 0.5 minutes
            "2024-01-01 11:01:00",  # Invalid: 61 minutes
            "2024-01-01 10:10:00",  # Invalid: distance 0.05
            "2024-01-01 10:10:00",  # Invalid: distance 101
        ]),
        "PULocationID": [1, 2, 3, 4, 5],
        "DOLocationID": [10, 20, 30, 40, 50],
        "trip_distance": [2.5, 1.0, 3.0, 0.05, 101.0],
    })


def test_only_valid_trips_are_retained(sample_data):
    result = preprocess(sample_data)

    assert len(result) == 1
    assert result.iloc[0]["duration"] == pytest.approx(10.0)


def test_location_ids_are_strings(sample_data):
    result = preprocess(sample_data)

    assert result["PULocationID"].map(
        lambda value: isinstance(value, str)
    ).all()

    assert result["DOLocationID"].map(
        lambda value: isinstance(value, str)
    ).all()


def test_only_expected_columns_are_returned(sample_data):
    result = preprocess(sample_data)

    expected_columns = [
        "PULocationID",
        "DOLocationID",
        "trip_distance",
        "duration",
    ]

    assert list(result.columns) == expected_columns


def test_original_dataframe_is_not_modified(sample_data):
    original = sample_data.copy(deep=True)

    preprocess(sample_data)

    pd.testing.assert_frame_equal(sample_data, original)
