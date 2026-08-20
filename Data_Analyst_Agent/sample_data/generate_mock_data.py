"""Generates a mock e-commerce sales dataset exercising every pipeline feature:
missing values, duplicate rows, dtype-messy strings, categoricals, a date column,
and injected outliers for anomaly detection."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)

N = 500
regions = ["North", "South", "East", "West"]
categories = ["Electronics", "Clothing", "Home & Garden", "Sports", "Books"]

dates = pd.date_range("2025-01-01", periods=N, freq="D")
region = rng.choice(regions, N, p=[0.3, 0.3, 0.2, 0.2])
category = rng.choice(categories, N, p=[0.25, 0.25, 0.2, 0.15, 0.15])
units_sold = rng.integers(1, 40, N)
unit_price = rng.normal(45, 15, N).clip(5).round(2)
discount_pct = rng.choice([0, 5, 10, 15, 20], N, p=[0.4, 0.2, 0.2, 0.1, 0.1])
revenue = (units_sold * unit_price * (1 - discount_pct / 100)).round(2)
customer_rating = rng.normal(4.2, 0.6, N).clip(1, 5).round(1)

df = pd.DataFrame(
    {
        "order_date": dates,
        "order_id": [f"ORD-{10000 + i}" for i in range(N)],
        "region": region,
        "category": category,
        "units_sold": units_sold,
        "unit_price": unit_price,
        "discount_pct": discount_pct,
        "revenue": revenue,
        "customer_rating": customer_rating,
    }
)

# Inject revenue outliers (data-entry-style spikes) for anomaly detection to catch.
outlier_idx = rng.choice(N, 8, replace=False)
df.loc[outlier_idx, "revenue"] = df.loc[outlier_idx, "revenue"] * rng.uniform(6, 12, 8)

# Inject missing values across a few columns.
for col, frac in [("customer_rating", 0.04), ("discount_pct", 0.02), ("region", 0.015)]:
    missing_idx = rng.choice(N, int(N * frac), replace=False)
    df.loc[missing_idx, col] = np.nan

# Make unit_price occasionally arrive as a messy string (still numeric after coercion).
df["unit_price"] = df["unit_price"].astype(object)
messy_idx = rng.choice(N, 10, replace=False)
df.loc[messy_idx, "unit_price"] = df.loc[messy_idx, "unit_price"].astype(str)

# Duplicate a handful of rows outright, as real exports often do.
dup_rows = df.sample(6, random_state=1)
df = pd.concat([df, dup_rows], ignore_index=True)

df = df.sample(frac=1, random_state=3).reset_index(drop=True)  # shuffle row order
df.to_csv("sample_data/ecommerce_sales_mock.csv", index=False)
print(f"Wrote {len(df)} rows to sample_data/ecommerce_sales_mock.csv")
