"""Module 5: Exploratory Data Analysis with Data Visualization."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CHARTS_DIR = ROOT_DIR / "outputs" / "charts"

sns.set_theme(style="whitegrid", palette="deep")
PALETTE = {0: "#D64541", 1: "#1F77B4"}


def generate_eda_charts() -> list[Path]:
    """Generate all required EDA visualization PNG charts."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_DIR / "dataset_part_2_wrangled.csv")
    df["Year"] = pd.to_datetime(df["Date"]).dt.year
    saved = []

    # 1. Flight Number vs Launch Site
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=200)
    sns.scatterplot(
        data=df, x="FlightNumber", y="LaunchSite", hue="Class",
        palette=PALETTE, s=75, alpha=0.88, ax=ax
    )
    ax.set_title("Flight Number vs. Launch Site (Landing Outcome)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Flight Number", fontsize=11)
    ax.set_ylabel("Launch Site", fontsize=11)
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles, ["Failure (0)", "Success (1)"], title="Landing Class", loc="lower right")
    p1 = CHARTS_DIR / "01_flight_vs_launch_site.png"
    fig.tight_layout()
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # 2. Payload Mass vs Launch Site
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=200)
    sns.scatterplot(
        data=df, x="PayloadMass", y="LaunchSite", hue="Class",
        palette=PALETTE, s=75, alpha=0.88, ax=ax
    )
    ax.set_title("Payload Mass (kg) vs. Launch Site", fontsize=13, fontweight="bold")
    ax.set_xlabel("Payload Mass (kg)", fontsize=11)
    ax.set_ylabel("Launch Site", fontsize=11)
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles, ["Failure (0)", "Success (1)"], title="Landing Class", loc="lower right")
    p2 = CHARTS_DIR / "02_payload_vs_launch_site.png"
    fig.tight_layout()
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)

    # 3. Success Rate by Orbit Type (Bar Chart)
    orbit_sr = (
        df.groupby("Orbit")["Class"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=200)
    bars = sns.barplot(data=orbit_sr, x="Orbit", y="Class", color="#1F77B4", ax=ax)
    for patch in bars.patches:
        h = patch.get_height()
        ax.annotate(
            f"{h:.0%}",
            (patch.get_x() + patch.get_width() / 2.0, h),
            ha="center", va="bottom", fontsize=9, fontweight="bold", xytext=(0, 3),
            textcoords="offset points",
        )
    ax.set_ylim(0, 1.15)
    ax.set_title("Landing Success Rate by Orbit Type", fontsize=13, fontweight="bold")
    ax.set_xlabel("Orbit Type", fontsize=11)
    ax.set_ylabel("Success Rate", fontsize=11)
    p3 = CHARTS_DIR / "03_success_rate_by_orbit.png"
    fig.tight_layout()
    fig.savefig(p3)
    plt.close(fig)
    saved.append(p3)

    # 4. Flight Number vs Orbit Type
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=200)
    sns.scatterplot(
        data=df, x="FlightNumber", y="Orbit", hue="Class",
        palette=PALETTE, s=70, alpha=0.88, ax=ax
    )
    ax.set_title("Flight Number vs. Orbit Type", fontsize=13, fontweight="bold")
    ax.set_xlabel("Flight Number", fontsize=11)
    ax.set_ylabel("Orbit Type", fontsize=11)
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles, ["Failure (0)", "Success (1)"], title="Landing Class", loc="lower right")
    p4 = CHARTS_DIR / "04_flight_vs_orbit.png"
    fig.tight_layout()
    fig.savefig(p4)
    plt.close(fig)
    saved.append(p4)

    # 5. Payload Mass vs Orbit Type
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=200)
    sns.scatterplot(
        data=df, x="PayloadMass", y="Orbit", hue="Class",
        palette=PALETTE, s=70, alpha=0.88, ax=ax
    )
    ax.set_title("Payload Mass (kg) vs. Orbit Type", fontsize=13, fontweight="bold")
    ax.set_xlabel("Payload Mass (kg)", fontsize=11)
    ax.set_ylabel("Orbit Type", fontsize=11)
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles, ["Failure (0)", "Success (1)"], title="Landing Class", loc="lower right")
    p5 = CHARTS_DIR / "05_payload_vs_orbit.png"
    fig.tight_layout()
    fig.savefig(p5)
    plt.close(fig)
    saved.append(p5)

    # 6. Yearly Launch Success Trend
    yearly = df.groupby("Year")["Class"].agg(["mean", "count"]).reset_index()
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=200)
    ax.plot(yearly["Year"], yearly["mean"] * 100, marker="o", linewidth=2.6, color="#1F77B4")
    for _, row in yearly.iterrows():
        ax.annotate(
            f"{row['mean']*100:.0f}%\n(n={int(row['count'])})",
            (row["Year"], row["mean"] * 100),
            textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5
        )
    ax.set_ylim(-5, 112)
    ax.set_title("Falcon 9 First-Stage Landing Success Rate Yearly Trend (2010–2020)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Year", fontsize=11)
    ax.set_ylabel("Success Rate (%)", fontsize=11)
    p6 = CHARTS_DIR / "06_yearly_success_trend.png"
    fig.tight_layout()
    fig.savefig(p6)
    plt.close(fig)
    saved.append(p6)

    print(f"Generated {len(saved)} EDA charts in {CHARTS_DIR}")
    return saved


if __name__ == "__main__":
    generate_eda_charts()
