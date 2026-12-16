"""Unit tests for stock_analysis module."""

from __future__ import annotations

import pandas as pd
import pytest

from src.stock_analysis import make_graph, parse_revenue_html

SAMPLE_HTML = """
<html><body>
<table><thead><tr><th>Annual</th></tr></thead><tbody><tr><td>2020</td><td>$1,000</td></tr></tbody></table>
<table>
  <thead><tr><th>Date</th><th>Revenue</th></tr></thead>
  <tbody>
    <tr><td>2021-03-31</td><td>$10,389</td></tr>
    <tr><td>2020-12-31</td><td>$10,744</td></tr>
    <tr><td>2020-09-30</td><td></td></tr>
    <tr><td>2009-06-30</td><td>$27</td></tr>
  </tbody>
</table>
</body></html>
"""


def test_parse_revenue_html_cleans_currency_and_empty_rows():
    df = parse_revenue_html(SAMPLE_HTML, table_index=1)
    assert list(df.columns) == ["Date", "Revenue"]
    assert len(df) == 3
    assert df.loc[0, "Revenue"] == "10389"
    assert df.loc[2, "Date"] == "2009-06-30"
    assert df.loc[2, "Revenue"] == "27"


def test_parse_revenue_html_invalid_table_index():
    with pytest.raises(ValueError, match="Expected at least"):
        parse_revenue_html(SAMPLE_HTML, table_index=5)


def test_make_graph_builds_two_subplot_traces():
    stock_df = pd.DataFrame(
        {
            "Date": ["2021-01-04", "2021-06-14", "2022-01-03"],
            "Close": [729.77, 617.69, 1199.78],
        }
    )
    revenue_df = pd.DataFrame(
        {
            "Date": ["2021-03-31", "2021-06-30"],
            "Revenue": ["10389", "11958"],
        }
    )

    fig = make_graph(stock_df, revenue_df, "Tesla")
    assert fig.layout.title.text == "Tesla"
    assert len(fig.data) == 2
    assert fig.data[0].name == "Share Price"
    assert len(fig.data[0].x) == 2
    assert fig.data[1].name == "Revenue"
    assert len(fig.data[1].x) == 1
