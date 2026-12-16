"""Module 6: Interactive Visual Analytics with Folium."""
from math import atan2, cos, radians, sin, sqrt
from pathlib import Path
import folium
from folium.features import DivIcon
from folium.plugins import MarkerCluster
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUT_DIR = ROOT_DIR / "outputs"
CHARTS_DIR = OUT_DIR / "charts"

PROXIMITY_POINTS = {
    "CCAFS SLC-40": {
        "site": (28.563197, -80.576820),
        "Coastline": (28.56367, -80.56798),
        "Railway": (28.57207, -80.58525),
        "Highway (Samuel C. Phillips Pkwy)": (28.56335, -80.57085),
        "City (Titusville)": (28.61220, -80.80755),
    }
}


def calculate_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute Haversine distance in kilometers between two coordinates."""
    r = 6373.0
    lat1_r, lon1_r = radians(lat1), radians(lon1)
    lat2_r, lon2_r = radians(lat2), radians(lon2)
    dlon = lon2_r - lon1_r
    dlat = lat2_r - lat1_r
    a = sin(dlat / 2) ** 2 + cos(lat1_r) * cos(lat2_r) * sin(dlon / 2) ** 2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return r * c


def build_folium_map() -> tuple[Path, dict]:
    """Generate interactive Folium HTML map and static summary charts."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_DIR / "spacex_launch_geo.csv")
    launch_sites = df.groupby("Launch Site", as_index=False)[["Lat", "Long", "class"]].agg(
        {"Lat": "first", "Long": "first", "class": ["count", "mean"]}
    )
    launch_sites.columns = ["Launch Site", "Lat", "Long", "Launches", "SuccessRate"]

    nasa_coord = [29.559684888503615, -95.0830971930759]
    site_map = folium.Map(location=[28.563197, -80.576820], zoom_start=5)

    # Launch site circles & markers
    for _, row in launch_sites.iterrows():
        coord = [row["Lat"], row["Long"]]
        folium.Circle(
            coord,
            radius=1000,
            color="#d35400",
            fill=True,
            popup=f"{row['Launch Site']} (Success: {row['SuccessRate']:.1%})",
        ).add_to(site_map)
        folium.Marker(
            coord,
            icon=DivIcon(
                icon_size=(20, 20),
                icon_anchor=(0, 0),
                html=f'<div style="font-size: 11px; color:#d35400;"><b>{row["Launch Site"]}</b></div>',
            ),
        ).add_to(site_map)

    # MarkerCluster for launch outcomes
    marker_cluster = MarkerCluster().add_to(site_map)
    for _, row in df.iterrows():
        color = "green" if row["class"] == 1 else "red"
        folium.Marker(
            location=[row["Lat"], row["Long"]],
            icon=folium.Icon(color="white", icon_color=color, icon="rocket", prefix="fa"),
            popup=(
                f"Flight {row['Flight Number']} | {row['Launch Site']} | "
                f"Orbit: {row['Orbit']} | Class: {row['class']}"
            ),
        ).add_to(marker_cluster)

    # Proximity lines from CCAFS SLC-40
    prox_distances = {}
    slc_coord = PROXIMITY_POINTS["CCAFS SLC-40"]["site"]
    for label, target in PROXIMITY_POINTS["CCAFS SLC-40"].items():
        if label == "site":
            continue
        dist = calculate_distance_km(slc_coord[0], slc_coord[1], target[0], target[1])
        prox_distances[label] = round(dist, 2)
        folium.PolyLine(locations=[slc_coord, target], weight=2, color="blue").add_to(site_map)
        folium.Marker(
            target,
            icon=DivIcon(
                icon_size=(20, 20),
                icon_anchor=(0, 0),
                html=f'<div style="font-size: 10px; color:#1f4e78;"><b>{label}: {dist:.2f} km</b></div>',
            ),
        ).add_to(site_map)

    html_path = OUT_DIR / "spacex_launch_sites.html"
    site_map.save(str(html_path))

    # Static Chart 1: Launch Site Geographic Overview & Success Rate
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=200)
    colors = ["#2E86AB", "#28A745", "#F39C12", "#8E44AD"]
    ax1.scatter(launch_sites["Long"], launch_sites["Lat"], s=launch_sites["Launches"] * 22, c=colors[:len(launch_sites)], alpha=0.85, edgecolors="black")
    for _, r in launch_sites.iterrows():
        ax1.annotate(
            f"{r['Launch Site']}\n({r['Launches']} launches, {r['SuccessRate']:.0%})",
            (r["Long"], r["Lat"]),
            textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8, fontweight="bold"
        )
    ax1.set_title("US SpaceX Launch Sites (Geo Distribution)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Longitude")
    ax1.set_ylabel("Latitude")
    ax1.set_xlim(-126, -74)
    ax1.set_ylim(25, 39)

    # Static Chart 2: Proximity Analysis Bar Chart
    labels = list(prox_distances.keys())
    vals = list(prox_distances.values())
    bars = ax2.barh(labels, vals, color=["#17A2B8", "#2E86AB", "#6C757D", "#D64541"])
    for bar, v in zip(bars, vals):
        ax2.text(v + 0.4, bar.get_y() + bar.get_height() / 2, f"{v:.2f} km", va="center", fontsize=9, fontweight="bold")
    ax2.set_xlim(0, max(vals) * 1.25)
    ax2.set_title("CCAFS SLC-40 Proximity Analysis", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Distance (km)")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "07_folium_site_and_proximity.png")
    plt.close(fig)

    print(f"Saved Folium map to {html_path} | Proximity distances (km): {prox_distances}")
    return html_path, prox_distances


if __name__ == "__main__":
    build_folium_map()
