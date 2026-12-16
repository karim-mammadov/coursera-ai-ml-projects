"""Module 4: Exploratory Data Analysis using SQLite."""
import json
import sqlite3
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUT_DIR = ROOT_DIR / "outputs"

SQL_QUERIES = {
    "q1_unique_launch_sites": (
        "Display the names of the unique launch sites in the space mission",
        "SELECT DISTINCT Launch_Site FROM SPACEXTABLE;",
    ),
    "q2_cca_launch_sites_5": (
        "Display 5 records where launch sites begin with the string 'CCA'",
        "SELECT Date, Booster_Version, Launch_Site, Payload, PAYLOAD_MASS__KG_, Orbit, Landing_Outcome "
        "FROM SPACEXTABLE WHERE Launch_Site LIKE 'CCA%' LIMIT 5;",
    ),
    "q3_nasa_crs_total_payload": (
        "Display the total payload mass carried by boosters launched by NASA (CRS)",
        "SELECT SUM(PAYLOAD_MASS__KG_) AS Total_Payload_Mass_KG "
        "FROM SPACEXTABLE WHERE Customer = 'NASA (CRS)';",
    ),
    "q4_f9_v11_avg_payload": (
        "Display average payload mass carried by booster version F9 v1.1",
        "SELECT ROUND(AVG(PAYLOAD_MASS__KG_), 2) AS Avg_Payload_Mass_KG "
        "FROM SPACEXTABLE WHERE Booster_Version LIKE 'F9 v1.1%';",
    ),
    "q5_first_ground_pad_success": (
        "List the date when the first successful landing outcome in ground pad was achieved",
        "SELECT MIN(Date) AS First_Ground_Pad_Success_Date "
        "FROM SPACEXTABLE WHERE Landing_Outcome = 'Success (ground pad)';",
    ),
    "q6_drone_ship_4000_6000": (
        "List boosters with success in drone ship and payload mass between 4000 and 6000 kg",
        "SELECT Booster_Version, PAYLOAD_MASS__KG_, Launch_Site "
        "FROM SPACEXTABLE WHERE Landing_Outcome = 'Success (drone ship)' "
        "AND PAYLOAD_MASS__KG_ > 4000 AND PAYLOAD_MASS__KG_ < 6000;",
    ),
    "q7_mission_outcome_counts": (
        "List the total number of successful and failure mission outcomes",
        "SELECT Mission_Outcome, COUNT(*) AS Total_Count "
        "FROM SPACEXTABLE GROUP BY Mission_Outcome ORDER BY Total_Count DESC;",
    ),
    "q8_max_payload_boosters": (
        "List booster versions that carried the maximum payload mass",
        "SELECT DISTINCT Booster_Version, PAYLOAD_MASS__KG_ "
        "FROM SPACEXTABLE WHERE PAYLOAD_MASS__KG_ = (SELECT MAX(PAYLOAD_MASS__KG_) FROM SPACEXTABLE);",
    ),
    "q9_2015_drone_ship_failures": (
        "List 2015 drone ship failure records with month, booster version, and launch site",
        "SELECT substr(Date, 6, 2) AS Month, Landing_Outcome, Booster_Version, Launch_Site "
        "FROM SPACEXTABLE WHERE Landing_Outcome = 'Failure (drone ship)' AND substr(Date, 1, 4) = '2015';",
    ),
    "q10_rank_landing_outcomes": (
        "Rank landing outcomes between 2010-06-04 and 2017-03-20 in descending order",
        "SELECT Landing_Outcome, COUNT(*) AS Outcome_Count "
        "FROM SPACEXTABLE WHERE Date BETWEEN '2010-06-04' AND '2017-03-20' "
        "GROUP BY Landing_Outcome ORDER BY Outcome_Count DESC;",
    ),
}


def run_sql_eda() -> dict:
    """Load Spacex.csv into SQLite and execute all 10 EDA queries."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_DIR / "Spacex.csv")
    db_path = DATA_DIR / "spacex.db"

    with sqlite3.connect(db_path) as conn:
        df.to_sql("SPACEXTABLE", conn, if_exists="replace", index=False)
        results = {}
        for key, (desc, query) in SQL_QUERIES.items():
            res_df = pd.read_sql_query(query, conn)
            results[key] = {
                "description": desc,
                "query": query,
                "columns": list(res_df.columns),
                "rows": res_df.to_dict(orient="records"),
            }
            print(f"[{key}] -> {len(res_df)} rows")

    out_json = OUT_DIR / "sql_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    run_sql_eda()
