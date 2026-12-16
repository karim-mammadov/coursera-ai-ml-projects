"""Module 3: Data Wrangling & Feature Engineering."""
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

BAD_OUTCOMES = {
    "False ASDS",
    "False Ocean",
    "False RTLS",
    "None ASDS",
    "None None",
}


def wrangle_dataset(input_csv: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Impute missing PayloadMass, create binary Class label, and one-hot encode features."""
    src = input_csv or (DATA_DIR / "dataset_part_1.csv")
    df = pd.read_csv(src)

    # Mean imputation for missing PayloadMass
    payload_mean = df["PayloadMass"].mean()
    df["PayloadMass"] = df["PayloadMass"].fillna(payload_mean)

    # Binary target: 1 for successful landing, 0 otherwise
    df["Class"] = df["Outcome"].apply(lambda x: 0 if str(x) in BAD_OUTCOMES else 1)

    part2_path = DATA_DIR / "dataset_part_2_wrangled.csv"
    df.to_csv(part2_path, index=False)

    # One-hot encode categorical columns for ML modeling
    features = df[
        [
            "FlightNumber",
            "PayloadMass",
            "Orbit",
            "LaunchSite",
            "Flights",
            "GridFins",
            "Reused",
            "Legs",
            "LandingPad",
            "Block",
            "ReusedCount",
            "Serial",
        ]
    ].copy()

    features_encoded = pd.get_dummies(
        features,
        columns=["Orbit", "LaunchSite", "LandingPad", "Serial"],
        dtype=float,
    )
    for col in ["GridFins", "Reused", "Legs"]:
        features_encoded[col] = features_encoded[col].astype(float)

    part3_path = DATA_DIR / "dataset_part_3_features.csv"
    features_encoded.to_csv(part3_path, index=False)

    success_rate = df["Class"].mean()
    print(
        f"Wrangled {len(df)} rows | Overall landing success rate: {success_rate:.2%} | "
        f"Encoded feature matrix shape: {features_encoded.shape}"
    )
    return df, features_encoded


if __name__ == "__main__":
    wrangle_dataset()
