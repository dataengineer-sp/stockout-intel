"""
StockOut Intel -- feature engineering + risk scoring pipeline.

Design note on acceleration:
  This code is written in plain pandas on purpose. On a GPU-equipped host
  (e.g. a GKE node with an NVIDIA GPU, or a notebook on Vertex Workbench)
  the *only* change needed is:

      %load_ext cudf.pandas
      import pandas as pd   # now backed by cuDF, same API

  Nothing below -- the groupby, the rolling windows, the merges -- has to be
  rewritten. That's the point of cudf.pandas: it's an accelerator, not a
  rewrite. For the nightly full-history batch job (years of data, billions
  of rows) the equivalent transform runs as a PySpark job with the RAPIDS
  Accelerator for Apache Spark enabled, which offloads the same groupBy/
  window/join stages to GPU executors without changing the Spark SQL/DataFrame
  code either.
"""
import time
import numpy as np
import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling velocity + demand-signal features per (store_id, sku_id) series.

    This groupby+rolling step is the classic RAPIDS-friendly bottleneck:
    it's embarrassingly parallel across ~60k independent series but pandas
    processes them with per-group Python/Cython overhead that doesn't
    scale linearly.
    """
    df = df.sort_values(["store_id", "sku_id", "date"]).copy()
    g = df.groupby(["store_id", "sku_id"], sort=False)["units_sold"]

    df["velocity_7d"] = g.transform(lambda s: s.rolling(7, min_periods=1).mean())
    df["velocity_14d"] = g.transform(lambda s: s.rolling(14, min_periods=1).mean())
    df["velocity_30d"] = g.transform(lambda s: s.rolling(30, min_periods=1).mean())
    df["velocity_std_14d"] = g.transform(lambda s: s.rolling(14, min_periods=1).std().fillna(0))
    df["sales_lag_1"] = g.shift(1).fillna(0)
    df["sales_lag_7"] = g.shift(7).fillna(0)

    # demand acceleration: is velocity trending up (e.g. cold & flu season starting)?
    df["velocity_trend"] = (df["velocity_7d"] - df["velocity_30d"]) / df["velocity_30d"].replace(0, np.nan)
    df["velocity_trend"] = df["velocity_trend"].fillna(0)

    return df


def score_risk(df: pd.DataFrame) -> pd.DataFrame:
    """Turn features into an interpretable 0-100 stockout risk score + days-to-stockout."""
    df = df.copy()
    safe_velocity = df["velocity_14d"].replace(0, 0.01)
    df["days_of_supply"] = df["on_hand_units"] / safe_velocity
    df["projected_stockout_date"] = df["date"] + pd.to_timedelta(
        df["days_of_supply"].clip(0, 60).round(), unit="D"
    )

    # Heuristic risk model (in production: trained gradient-boosted model,
    # e.g. XGBoost on cuDF-prepared features via RAPIDS -- same feature
    # columns feed straight in). Days-of-supply against a 14-day replenishment
    # cycle is the primary driver; a rising demand trend or volatile velocity
    # only push the score up further once supply is already tight -- they
    # shouldn't be able to manufacture risk on their own for a well-stocked item.
    dos_risk = np.clip(100 - df["days_of_supply"] * 7, 0, 100)
    trend_bonus = np.clip(df["velocity_trend"] * 25, 0, 20)
    volatility_bonus = np.clip(df["velocity_std_14d"] / safe_velocity * 10, 0, 10)

    df["risk_score"] = np.clip(
        dos_risk + (trend_bonus + volatility_bonus) * (dos_risk / 100), 0, 100
    ).round(1)
    df["risk_tier"] = pd.cut(
        df["risk_score"], bins=[-1, 30, 60, 80, 101],
        labels=["Low", "Watch", "High", "Critical"]
    )
    return df


def run_pipeline(csv_path: str, as_of_date: str | None = None) -> tuple[pd.DataFrame, dict]:
    """End-to-end: load -> engineer -> score -> today's ranked snapshot. Returns (result_df, timings)."""
    timings = {}

    t0 = time.perf_counter()
    df = pd.read_csv(csv_path, parse_dates=["date"])
    timings["load_seconds"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    df = engineer_features(df)
    timings["feature_engineering_seconds"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    df = score_risk(df)
    timings["scoring_seconds"] = time.perf_counter() - t0

    timings["total_seconds"] = sum(timings.values())
    timings["rows"] = len(df)

    as_of = df["date"].max() if as_of_date is None else pd.Timestamp(as_of_date)
    today_snapshot = df[df["date"] == as_of].sort_values("risk_score", ascending=False)

    return df, timings, today_snapshot


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/stockout_intel/pos_data_small.csv"
    full_df, timings, snapshot = run_pipeline(path)
    print(f"\n=== {path} ===")
    for k, v in timings.items():
        print(f"  {k}: {v}")
    print("\nTop 10 highest-risk SKU-store combos today:")
    cols = ["date", "store_id", "sku_id", "category", "on_hand_units",
            "velocity_14d", "days_of_supply", "risk_score", "risk_tier"]
    print(snapshot[cols].head(10).to_string(index=False))
