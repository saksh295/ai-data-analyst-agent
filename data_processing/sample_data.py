"""Reproducible demo dataset used by the 'Load sample data' button and by tests."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_sales_sample(rows: int = 600, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    products = {"Laptop": 900, "Phone": 600, "Tablet": 400, "Monitor": 250, "Headphones": 120, "Keyboard": 60}
    regions = ["North", "South", "East", "West"]
    dates = pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 730, rows), unit="D")
    product = rng.choice(list(products), rows, p=[0.12, 0.2, 0.14, 0.14, 0.2, 0.2])
    quantity = rng.integers(1, 10, rows)
    price = np.array([products[p] for p in product]) * rng.uniform(0.9, 1.1, rows)
    revenue = (quantity * price).round(2)
    cost_ratio = rng.uniform(0.55, 0.8, rows)
    df = pd.DataFrame({
        "order_id": np.arange(1001, 1001 + rows),
        "order_date": dates,
        "product": product,
        "region": rng.choice(regions, rows),
        "quantity": quantity,
        "unit_price": price.round(2),
        "revenue": revenue,
        "profit": (revenue * (1 - cost_ratio)).round(2),
    }).sort_values("order_date").reset_index(drop=True)
    # realistic imperfections for the demo: missing values, a duplicate and an outlier
    df.loc[rng.choice(rows, 12, replace=False), "region"] = np.nan
    df.loc[rng.choice(rows, 8, replace=False), "quantity"] = np.nan
    df.loc[5, "revenue"] = df["revenue"].max() * 4
    df = pd.concat([df, df.iloc[[10]]], ignore_index=True)
    return df
