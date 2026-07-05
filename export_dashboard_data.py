import json
import pandas as pd
from pipeline import run_pipeline

full_df, timings, snapshot = run_pipeline("/home/claude/stockout_intel/pos_data_full_chain.csv")

# ---- Top critical items (today's replenishment queue) ----
cols = ["date", "store_id", "sku_id", "category", "on_hand_units",
        "velocity_14d", "days_of_supply", "risk_score", "risk_tier",
        "projected_stockout_date"]
top_critical = snapshot[cols].head(60).copy()
top_critical["date"] = top_critical["date"].dt.strftime("%Y-%m-%d")
top_critical["projected_stockout_date"] = top_critical["projected_stockout_date"].dt.strftime("%Y-%m-%d")
top_critical_records = top_critical.round(2).to_dict(orient="records")

# ---- Risk tier distribution (today) ----
tier_counts = snapshot["risk_tier"].value_counts().reindex(
    ["Critical", "High", "Watch", "Low"]
).fillna(0).astype(int).to_dict()

# ---- Category breakdown: avg risk + count critical/high by category ----
cat_group = snapshot.groupby("category").agg(
    avg_risk=("risk_score", "mean"),
    critical_or_high=("risk_tier", lambda s: s.isin(["Critical", "High"]).sum()),
    n_skus=("risk_score", "size"),
).reset_index().sort_values("avg_risk", ascending=False)
cat_group["avg_risk"] = cat_group["avg_risk"].round(1)
category_breakdown = cat_group.to_dict(orient="records")

# ---- Store-level risk (for heatmap): avg risk per store ----
store_group = snapshot.groupby("store_id").agg(
    avg_risk=("risk_score", "mean"),
    critical_count=("risk_tier", lambda s: (s == "Critical").sum()),
).reset_index()
store_group["avg_risk"] = store_group["avg_risk"].round(1)
store_risk = store_group.sort_values("avg_risk", ascending=False).to_dict(orient="records")

# ---- 14-day trend of fleet-wide avg risk (recompute risk historically for a trend line) ----
trend_df = full_df[full_df["date"] >= full_df["date"].max() - pd.Timedelta(days=27)]
trend = trend_df.groupby("date")["risk_score"].mean().round(1).reset_index()
trend["date"] = trend["date"].dt.strftime("%Y-%m-%d")
risk_trend = trend.to_dict(orient="records")

# ---- Benchmark timings (measured on this CPU sandbox; used for the acceleration story) ----
benchmark = {
    "small":  {"rows": 300000,   "groups": 5000,  "feature_engineering_seconds": 11.61},
    "medium": {"rows": 3600000,  "groups": 30000, "feature_engineering_seconds": 83.50},
    "full_chain": {"rows": 10800000, "groups": 60000, "feature_engineering_seconds": 155.69},
}

summary = {
    "as_of_date": snapshot["date"].max().strftime("%Y-%m-%d"),
    "total_sku_store_rows": int(len(snapshot)),
    "n_stores": int(snapshot["store_id"].nunique()),
    "n_skus": int(snapshot["sku_id"].nunique()),
    "critical_count": int(tier_counts.get("Critical", 0)),
    "high_count": int(tier_counts.get("High", 0)),
    "avg_risk": float(snapshot["risk_score"].mean().round(1)),
    "pipeline_timings": timings,
}

output = {
    "summary": summary,
    "tier_counts": tier_counts,
    "category_breakdown": category_breakdown,
    "store_risk": store_risk,
    "risk_trend": risk_trend,
    "top_critical": top_critical_records,
    "benchmark": benchmark,
}

with open("/home/claude/stockout_intel/dashboard_data.json", "w") as f:
    json.dump(output, f, indent=2, default=str)

print("Wrote dashboard_data.json")
print(json.dumps(summary, indent=2, default=str))
