"""Module 2: Falcon 9 & Falcon Heavy Launch Records Web Scraping."""
from pathlib import Path
from bs4 import BeautifulSoup
import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
WIKI_URL = (
    "https://en.wikipedia.org/w/index.php?"
    "title=List_of_Falcon_9_and_Falcon_Heavy_launches&oldid=1027686922"
)


def parse_launch_table_html(html_text: str) -> pd.DataFrame:
    """Parse Falcon 9 launch tables from Wikipedia HTML using BeautifulSoup."""
    soup = BeautifulSoup(html_text, "html.parser")
    tables = soup.find_all("table", class_="wikitable plainrowheaders collapsible")
    records = []
    for table in tables:
        for rows in table.find_all("tr"):
            if rows.th and rows.th.string and rows.th.string.strip().isdigit():
                flight_no = rows.th.string.strip()
                cells = rows.find_all("td")
                if len(cells) >= 9:
                    date_time = cells[0].get_text(" ", strip=True)
                    version = cells[1].get_text(" ", strip=True)
                    launch_site = cells[2].get_text(" ", strip=True)
                    payload = cells[3].get_text(" ", strip=True)
                    payload_mass = cells[4].get_text(" ", strip=True)
                    orbit = cells[5].get_text(" ", strip=True)
                    customer = cells[6].get_text(" ", strip=True)
                    launch_outcome = cells[7].get_text(" ", strip=True)
                    booster_landing = cells[8].get_text(" ", strip=True)
                    records.append(
                        {
                            "Flight No.": int(flight_no),
                            "Date and time": date_time,
                            "Version Booster": version,
                            "Launch site": launch_site,
                            "Payload": payload,
                            "Payload mass": payload_mass,
                            "Orbit": orbit,
                            "Customer": customer,
                            "Launch outcome": launch_outcome,
                            "Booster landing": booster_landing,
                        }
                    )
    return pd.DataFrame(records)


def collect_web_scraped_data() -> pd.DataFrame:
    """Fetch Wikipedia launch records (falling back to Spacex.csv if rate-limited)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / "spacex_web_scraped.csv"
    try:
        resp = requests.get(
            WIKI_URL,
            timeout=15,
            headers={"User-Agent": "IBM-DS-Capstone/1.0 (educational)"},
        )
        if resp.status_code == 200:
            df = parse_launch_table_html(resp.text)
            if not df.empty:
                df.to_csv(out_path, index=False)
                print(f"Scraped {len(df)} rows from Wikipedia.")
                return df
    except requests.RequestException:
        pass

    # Fallback to archived SpaceX launch CSV when Wikipedia blocks automated requests
    fallback_path = DATA_DIR / "Spacex.csv"
    df = pd.read_csv(fallback_path)
    df.to_csv(out_path, index=False)
    print(f"Loaded {len(df)} launch records from archived SpaceX dataset.")
    return df


if __name__ == "__main__":
    collect_web_scraped_data()
