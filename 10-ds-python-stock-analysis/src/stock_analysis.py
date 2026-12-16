"""Stock and revenue data extraction and dashboard plotting utilities."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import requests
import yfinance as yf
from bs4 import BeautifulSoup
from plotly.subplots import make_subplots


def fetch_stock_data(ticker: str, period: str = "max") -> pd.DataFrame:
    """Download historical stock data for a ticker and reset the Date index."""
    stock = yf.Ticker(ticker)
    data = stock.history(period=period)
    data.reset_index(inplace=True)
    return data


def parse_revenue_html(html_text: str, table_index: int = 1) -> pd.DataFrame:
    """Parse quarterly revenue table from HTML into a cleaned DataFrame."""
    soup = BeautifulSoup(html_text, "html.parser")
    tables = soup.find_all("table")
    if table_index >= len(tables):
        raise ValueError(
            f"Expected at least {table_index + 1} tables, found {len(tables)}"
        )

    tbody = tables[table_index].find("tbody")
    if tbody is None:
        raise ValueError("Selected table does not contain a <tbody> element")

    rows = []
    for row in tbody.find_all("tr"):
        cols = row.find_all("td")
        if len(cols) >= 2:
            rows.append(
                {
                    "Date": cols[0].text.strip(),
                    "Revenue": cols[1].text.strip(),
                }
            )

    revenue_df = pd.DataFrame(rows, columns=["Date", "Revenue"])
    revenue_df["Revenue"] = revenue_df["Revenue"].str.replace(
        r",|\$", "", regex=True
    )
    revenue_df.dropna(inplace=True)
    revenue_df = revenue_df[revenue_df["Revenue"] != ""].reset_index(drop=True)
    return revenue_df


def fetch_revenue_data(url: str, table_index: int = 1, timeout: int = 30) -> pd.DataFrame:
    """Fetch HTML from URL and parse the quarterly revenue DataFrame."""
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return parse_revenue_html(response.text, table_index=table_index)


def make_graph(
    stock_data: pd.DataFrame,
    revenue_data: pd.DataFrame,
    stock: str,
) -> go.Figure:
    """Build a two-panel Plotly dashboard of historical share price and revenue."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        subplot_titles=("Historical Share Price", "Historical Revenue"),
        vertical_spacing=0.3,
    )

    stock_dates = pd.to_datetime(stock_data["Date"]).dt.tz_localize(None)
    revenue_dates = pd.to_datetime(revenue_data["Date"]).dt.tz_localize(None)

    stock_data_specific = stock_data[stock_dates <= pd.Timestamp("2021-06-14")]
    revenue_data_specific = revenue_data[revenue_dates <= pd.Timestamp("2021-04-30")]

    fig.add_trace(
        go.Scatter(
            x=pd.to_datetime(stock_data_specific["Date"]).dt.tz_localize(None),
            y=stock_data_specific["Close"].astype(float),
            name="Share Price",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=pd.to_datetime(revenue_data_specific["Date"]).dt.tz_localize(None),
            y=revenue_data_specific["Revenue"].astype(float),
            name="Revenue",
        ),
        row=2,
        col=1,
    )

    fig.update_xaxes(title_text="Date", row=1, col=1)
    fig.update_xaxes(title_text="Date", row=2, col=1)
    fig.update_yaxes(title_text="Price ($US)", row=1, col=1)
    fig.update_yaxes(title_text="Revenue ($US Millions)", row=2, col=1)
    fig.update_layout(
        showlegend=False,
        height=900,
        title=stock,
        xaxis_rangeslider_visible=True,
    )
    return fig
