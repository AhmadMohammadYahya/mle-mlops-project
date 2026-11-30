
import pandas as pd


# Model input features
FEATURES = [
    "PULocationID",
    "DOLocationID",
    "trip_distance",
]

# Model prediction target
TARGET = "duration"


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare NYC Green Taxi data for model training.

    Steps:
    1. Calculate trip duration in minutes.
    2. Filter invalid trip durations.
    3. Filter invalid trip distances.
    4. Convert location IDs to categorical strings.
    5. Keep only model features and target.
    """

    # Work on a copy so that the original DataFrame remains unchanged.
    df = df.copy()

    # Calculate trip duration in minutes.
    df[TARGET] = (
        df["lpep_dropoff_datetime"] - df["lpep_pickup_datetime"]
    ).dt.total_seconds() / 60

    # Keep trips between 1 and 60 minutes.
    df = df[
        (df[TARGET] >= 1) &
        (df[TARGET] <= 60)
    ].copy()

    # Keep trips with a distance between 0.1 and 100 miles.
    df = df[df["trip_distance"].between(0.1, 100)].copy()

    # Location IDs represent categories, not numerical quantities.
    df[["PULocationID", "DOLocationID"]] = (
        df[["PULocationID", "DOLocationID"]].astype(str)
    )

    # Return only the columns required by our model.
    return df[FEATURES + [TARGET]]
