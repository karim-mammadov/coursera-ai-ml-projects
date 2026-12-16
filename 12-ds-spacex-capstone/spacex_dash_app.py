"""Interactive Plotly Dash Dashboard for SpaceX Launch Records."""
from pathlib import Path
import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import pandas as pd
import plotly.express as px

DATA_PATH = Path(__file__).resolve().parent / "data" / "spacex_launch_dash.csv"
spacex_df = pd.read_csv(DATA_PATH)
max_payload = spacex_df["Payload Mass (kg)"].max()
min_payload = spacex_df["Payload Mass (kg)"].min()

app = dash.Dash(__name__)

site_options = [{"label": "All Sites", "value": "ALL"}] + [
    {"label": s, "value": s} for s in sorted(spacex_df["Launch Site"].unique())
]

app.layout = html.Div(
    children=[
        html.H1(
            "SpaceX Launch Records Dashboard",
            style={"textAlign": "center", "color": "#503D36", "font-size": 40},
        ),
        dcc.Dropdown(
            id="site-dropdown",
            options=site_options,
            value="ALL",
            placeholder="Select a Launch Site here",
            searchable=True,
        ),
        html.Br(),
        html.Div(dcc.Graph(id="success-pie-chart")),
        html.Br(),
        html.P("Payload range (Kg):"),
        dcc.RangeSlider(
            id="payload-slider",
            min=0,
            max=10000,
            step=1000,
            marks={i: str(i) for i in range(0, 10001, 2500)},
            value=[min_payload, max_payload],
        ),
        html.Div(dcc.Graph(id="success-payload-scatter-chart")),
    ]
)


@app.callback(
    Output(component_id="success-pie-chart", component_property="figure"),
    Input(component_id="site-dropdown", component_property="value"),
)
def get_pie_chart(entered_site: str):
    if entered_site == "ALL":
        fig = px.pie(
            spacex_df,
            values="class",
            names="Launch Site",
            title="Total Success Launches By Site",
        )
        return fig
    filtered = spacex_df[spacex_df["Launch Site"] == entered_site]
    counts = filtered["class"].value_counts().reset_index()
    counts.columns = ["class", "count"]
    counts["Outcome"] = counts["class"].map({1: "Success (1)", 0: "Failure (0)"})
    return px.pie(
        counts,
        values="count",
        names="Outcome",
        title=f"Total Success Launches for site {entered_site}",
    )


@app.callback(
    Output(component_id="success-payload-scatter-chart", component_property="figure"),
    [
        Input(component_id="site-dropdown", component_property="value"),
        Input(component_id="payload-slider", component_property="value"),
    ],
)
def get_scatter_chart(entered_site: str, payload_range: list[float]):
    low, high = payload_range
    mask = (spacex_df["Payload Mass (kg)"] >= low) & (
        spacex_df["Payload Mass (kg)"] <= high
    )
    filtered = spacex_df[mask]
    if entered_site != "ALL":
        filtered = filtered[filtered["Launch Site"] == entered_site]
    return px.scatter(
        filtered,
        x="Payload Mass (kg)",
        y="class",
        color="Booster Version Category",
        title=(
            "Correlation between Payload and Success for all Sites"
            if entered_site == "ALL"
            else f"Correlation between Payload and Success for {entered_site}"
        ),
    )


if __name__ == "__main__":
    app.run(debug=False, port=8050)
