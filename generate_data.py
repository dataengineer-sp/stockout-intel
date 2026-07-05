"""
Simulates the raw data a mid-size retail chain would land in Cloud Storage daily
and stage into BigQuery: daily unit sales + on-hand inventory per (store, SKU).

In production:
  POS systems -> Cloud Storage (parquet, partitioned by date) -> BigQuery (external/native table)
Here we generate the same shape of data locally so the feature-engineering
pipeline and benchmark are working against something realistic.
"""
import numpy as np
import pandas as pd

def generate(n_stores=300, n_skus=200, n_days=180, seed=7):
    rng = np.random.default_rng(seed)

    stores = np.arange(n_stores)
    skus = np.arange(n_skus)
    categories = rng.choice(
        ["Cold & Flu", "Snacks", "Household", "Baby Care", "Beauty", "Beverages"],
        size=n_skus,
    )
    sku_base_velocity = rng.gamma(shape=2.0, scale=3.0, size=n_skus)  # avg units/day
    store_traffic_factor = rng.normal(1.0, 0.25, size=n_stores).clip(0.4, 2.0)

    dates = pd.date_range("2026-01-01", periods=n_days, freq="D")

    # Build full (store x sku x day) panel -- this is the scale driver.
    store_idx, sku_idx, day_idx = np.meshgrid(stores, skus, np.arange(n_days), indexing="ij")
    store_idx = store_idx.ravel()
    sku_idx = sku_idx.ravel()
    day_idx = day_idx.ravel()

    n = store_idx.shape[0]
    base = sku_base_velocity[sku_idx] * store_traffic_factor[store_idx]

    # weekly seasonality + noise + occasional promo spikes
    dow = day_idx % 7
    weekend_lift = np.where(np.isin(dow, [5, 6]), 1.35, 1.0)
    promo = rng.random(n) < 0.02
    promo_lift = np.where(promo, rng.uniform(1.8, 3.0, n), 1.0)
    noise = rng.normal(1.0, 0.2, n).clip(0.1, None)

    units_sold = rng.poisson(np.clip(base * weekend_lift * promo_lift * noise, 0.05, None))

    df = pd.DataFrame({
        "date": dates[day_idx],
        "store_id": store_idx,
        "sku_id": sku_idx,
        "category": categories[sku_idx],
        "units_sold": units_sold,
        "on_promo": promo,
    })

    # on-hand inventory: start with ~14 days of expected supply, deplete with sales,
    # replenish periodically. Vectorized across all (store, sku) series at once:
    # reshape to a (n_groups, n_days) matrix and sweep across the day axis
    # (n_days iterations total, not n_rows) -- keeps generation fast at scale.
    df = df.sort_values(["store_id", "sku_id", "date"]).reset_index(drop=True)
    n_groups = n_stores * n_skus
    sales_matrix = df["units_sold"].to_numpy().reshape(n_groups, n_days)

    group_store = df["store_id"].to_numpy().reshape(n_groups, n_days)[:, 0]
    group_sku = df["sku_id"].to_numpy().reshape(n_groups, n_days)[:, 0]
    # Target ~10 days of supply per replenishment, not a generous 14 -- a
    # realistic just-in-time retail replenishment target rather than a buffer
    # so large nothing can ever run low.
    start_stock = (sku_base_velocity[group_sku] * store_traffic_factor[group_store] * 10).round()

    # A subset of (store, sku) series represent real supply-chain friction:
    # longer replenishment cycles and partial-fill deliveries. These are the
    # combinations that should surface as Watch/High/Critical risk.
    n_problem = int(n_groups * 0.12)
    problem_idx = rng.choice(n_groups, size=n_problem, replace=False)
    replenish_cycle_per_group = np.full(n_groups, 7)
    fill_rate_per_group = np.full(n_groups, 0.95)
    replenish_cycle_per_group[problem_idx] = rng.integers(11, 18, size=n_problem)
    fill_rate_per_group[problem_idx] = rng.uniform(0.35, 0.7, size=n_problem)

    on_hand_matrix = np.empty_like(sales_matrix, dtype=float)
    stock = start_stock.copy()
    days_since_replenish = np.zeros(n_groups, dtype=int)
    for day in range(n_days):
        due = days_since_replenish >= replenish_cycle_per_group
        stock = np.where(due, stock + start_stock * fill_rate_per_group, stock)
        days_since_replenish = np.where(due, 0, days_since_replenish + 1)
        stock = np.maximum(stock - sales_matrix[:, day], 0)
        on_hand_matrix[:, day] = stock

    df["on_hand_units"] = on_hand_matrix.reshape(-1)
    return df


if __name__ == "__main__":
    for label, (stores, skus, days) in {
        "small": (50, 100, 60),
        "medium": (150, 200, 120),
        "full_chain": (300, 200, 180),
    }.items():
        df = generate(stores, skus, days)
        path = f"/home/claude/stockout_intel/pos_data_{label}.csv"
        df.to_csv(path, index=False)
        print(f"{label:12s} rows={len(df):>10,}  stores={stores:4d} skus={skus:4d} days={days:4d}  -> {path}")
