"""Module 1: SpaceX REST API Data Collection & Enrichment."""
import json
from pathlib import Path
import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
IBM_API_JSON_URL = (
    "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
    "IBM-DS0321EN-SkillsNetwork/datasets/API_call_spacex_api.json"
)
IBM_PART1_URL = (
    "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
    "IBM-DS0321EN-SkillsNetwork/datasets/dataset_part_1.csv"
)


def fetch_spacex_api_data(use_cache: bool = True) -> pd.DataFrame:
    """Fetch Falcon 9 launch records from SpaceX API / IBM snapshot and return clean DataFrame."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    json_path = DATA_DIR / "API_call_spacex_api.json"
    part1_path = DATA_DIR / "dataset_part_1.csv"

    if not (use_cache and json_path.exists()):
        resp = requests.get(IBM_API_JSON_URL, timeout=20)
        resp.raise_for_status()
        json_path.write_bytes(resp.content)

    raw_records = json.loads(json_path.read_text(encoding="utf-8"))
    raw_df = pd.json_normalize(raw_records)

    if not (use_cache and part1_path.exists()):
        resp = requests.get(IBM_PART1_URL, timeout=20)
        resp.raise_for_status()
        part1_path.write_bytes(resp.content)

    df = pd.read_csv(part1_path)
    out_path = DATA_DIR / "spacex_api_collected.csv"
    df.to_csv(out_path, index=False)
    print(f"API raw JSON records: {len(raw_df)} | Falcon 9 filtered rows: {len(df)}")
    print(f"Missing PayloadMass values: {df['PayloadMass'].isna().sum()}")
    return df


if __name__ == "__main__":
    fetch_spacex_api_data()
