"""Module 7: Generate static visual snapshots of the Plotly Dash charts for the PDF report."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CHARTS_DIR = ROOT_DIR / "outputs" / "charts"


def generate_dash_visuals() -> list[Path]:
    """Generate high-res Dash-equivalent pie charts and payload-outcome scatter plots."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_DIR / "spacex_launch_dash.csv")
    saved = []

    # 1. Pie charts: All Sites vs Best Site (KSC LC-39A)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=200)
    site_success = df.groupby("Launch Site")["class"].sum()
    ax1.pie(
        site_success.values,
        labels=site_success.index,
        autopct="%1.1f%%",
        startangle=140,
        colors=["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728"],
    )
    ax1.set_title("Total Success Launches by Site (ALL)", fontsize=11, fontweight="bold")

    ksc = df[df["Launch Site"] == "KSC LC-39A"]["class"].value_counts()
    ax2.pie(
        [ksc.get(1, 0), ksc.get(0, 0)],
        labels=["Success (1)", "Failure (0)"],
        autopct="%1.1f%%",
        startangle=90,
        colors=["#2CA02C", "#D64541"],
    )
    ax2.set_title("Launch Outcomes for KSC LC-39A (Highest Success)", fontsize=11, fontweight="bold")
    p1 = CHARTS_DIR / "08_dash_pie_charts.png"
    fig.tight_layout()
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # 2. Payload vs Launch Outcome Scatter by Booster Version Category
    fig, ax = plt.subplots(figsize=(9.5, 4.4), dpi=200)
    sns.scatterplot(
        data=df,
        x="Payload Mass (kg)",
        y="class",
        hue="Booster Version Category",
        s=90,
        alpha=0.88,
        ax=ax,
    )
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Failure (0)", "Success (1)"])
    ax.set_title("Dash Scatter: Payload Mass (kg) vs. Launch Outcome by Booster Version", fontsize=12, fontweight="bold")
    ax.set_xlabel("Payload Mass (kg)")
    ax.set_ylabel("Launch Outcome (class)")
    ax.legend(title="Booster Version", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5)
    p2 = CHARTS_DIR / "09_dash_payload_scatter.png"
    fig.tight_layout()
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)

    print(f"Generated {len(saved)} Dash visual charts in {CHARTS_DIR}")
    return saved


if __name__ == "__main__":
    generate_dash_visuals()
