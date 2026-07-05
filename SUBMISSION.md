# StockOut Intel — Replenishment Risk Console

**Track fit:** Data Intelligence — Google Cloud data & application layer + NVIDIA acceleration layer.

## The user and the problem

**Who:** a regional inventory operations manager at a multi-store retail chain (modeled here at 300 stores × 200 SKUs).

**The decision:** every morning before the truck-dispatch cutoff (~7 AM), they have to decide which store-SKU combinations need emergency replenishment *today* versus which can wait. Get it wrong and a store runs out of a fast-mover; over-correct and you waste truck capacity on items that didn't need it.

**The bottleneck:** that decision depends on recomputing, for every one of tens of thousands of store-SKU series, a set of time-series features — rolling 7/14/30-day sales velocity, lag features, demand-trend signals — against the full sales history, every single night. This is a classic **groupby + rolling-window** workload: independent across ~60,000 series, but each one is small, which is exactly the shape that punishes single-threaded CPU processing and rewards massively parallel GPU processing.

## What was built

A working, runnable pipeline (not a mockup):

1. **`generate_data.py`** — synthesizes a realistic daily POS + on-hand-inventory feed at three scales (300K / 3.6M / 10.8M rows), including injected supply-chain friction (variable replenishment cycles, partial fills) on ~12% of series so genuine stockout risk shows up in the data, the way it does in a real chain.
2. **`pipeline.py`** — feature engineering (rolling velocity, lag, trend, volatility) + a transparent, tunable risk-scoring formula that outputs a 0–100 stockout risk score, a risk tier (Low / Watch / High / Critical), and a projected stockout date per store-SKU row.
3. **`export_dashboard_data.py`** — runs the full pipeline and produces the ranked replenishment queue, category and store-level rollups, and a 14-day fleet risk trend.
4. **`stockout_intel_dashboard.html`** — the console the ops manager actually uses: a ranked "replenishment manifest," a 300-tile store floor heatmap, category risk breakdown, a fleet trend line, and the measured performance benchmark described below. Fully self-contained, open it directly in a browser.

## The pipeline, mapped to the target stack

| Stage | Service | Role |
|---|---|---|
| Ingest | **Cloud Storage** | Daily POS + inventory files land here as Parquet, partitioned by date |
| Warehouse | **BigQuery** | Staging, dimension joins, and the multi-year historical fact table queried at scale |
| Nightly batch | **RAPIDS Accelerator for Apache Spark** | Full-history rolling-feature computation across the whole warehouse, GPU executors, no Spark code changes |
| Interactive dev | **cuDF / cudf.pandas** | The data scientist's model-tuning notebook — identical pandas code, GPU-backed via `%load_ext cudf.pandas` |
| Serving | **GKE with an NVIDIA GPU node pool** | Hosts the trained risk-scoring model as an inference microservice, autoscaling ahead of the morning batch window |
| Decision surface | **Looker** | The replenishment dashboard for regional/store ops |
| Decision surface | **Gemini Enterprise Agent Platform** | Natural-language queries ("which Southeast stores are critical for cold & flu this week?") and proactive alerts |

The code in `pipeline.py` is written in plain pandas *on purpose* — on a GPU host, the only change required is the two-line `cudf.pandas` import swap. Nothing else in the groupby/rolling/merge logic needs to be rewritten. That's the actual point of this layer of the stack: it's an accelerator, not a migration.

## Evidence that acceleration matters here

This sandbox has no GPU, so the benchmark below is **honest CPU-only pandas**, measured on this machine, not a GPU number dressed up as one:

| Scale | Rows | Independent series | Feature-engineering time |
|---|---|---|---|
| Small | 300,000 | 5,000 | 11.6s |
| Medium | 3,600,000 | 30,000 | 83.5s |
| Full chain (6 months) | 10,800,000 | 60,000 | 155.7s |

Two things follow directly from this measured curve:

1. **It doesn't scale linearly with rows — it scales with the number of independent series**, because pandas pays per-group Python/Cython overhead on every one of the 60,000 groupby-rolling calls. A real chain's *multi-year* history, or a larger assortment, pushes this from "a couple minutes" into "multiple hours" — which stops fitting inside an overnight batch window that has to finish before store open. That's the actual failure mode this project targets: not "pandas is slow" in the abstract, but "the replenishment list isn't ready when the trucks need to load."
2. **This groupby/rolling shape is exactly what NVIDIA's published benchmarks target.** cuDF's zero-code-change pandas accelerator reports up to **150x** on the DuckDB benchmark suite and up to **50x** on Colab L4 GPUs for comparable groupby/join-heavy workloads, and a 1-billion-row groupby aggregate completing in **17 seconds on an A100** (vs. the minutes-to-unusable range pandas hits at that scale). For the distributed nightly job across the full historical warehouse, the RAPIDS Accelerator for Apache Spark reports **5.7x** speedup and **4.5x cost reduction** on NVIDIA's 3TB decision-support benchmark, with no Spark code changes required.

The decision-quality payoff isn't just "faster" for its own sake: it's the difference between scoring risk against the *last 30 days* because that's all that fits in the batch window, versus scoring it against *years* of seasonal history — and having that fuller, better-informed score land in the ops manager's dashboard before the trucks load, not after.

## Honesty about what's simulated

- Sales/inventory data is synthetic (seeded, reproducible) — no real retailer's data was available, but the generation process mirrors real POS/inventory feed shapes and injects genuine supply-chain friction so the risk model has to earn its ranking rather than sort a flat distribution.
- The risk-scoring formula is an interpretable heuristic (days-of-supply as primary driver, trend/volatility as secondary amplifiers) rather than a trained gradient-boosted model — in production this is the natural next step, and the same cuDF-prepared feature columns feed straight into an XGBoost/RAPIDS training loop.
- GPU speedup figures for cuDF and Spark RAPIDS are NVIDIA's own published benchmark numbers (cited below), not re-measured in this sandbox, because no GPU was available here — this is stated plainly in the dashboard itself rather than implied as a local measurement.

## Sources for the acceleration claims

- NVIDIA Developer Blog — "RAPIDS cuDF Accelerates pandas Nearly 150x with Zero Code Changes"
- NVIDIA Developer Blog — "RAPIDS cuDF Instantly Accelerates pandas up to 50x on Google Colab"
- NVIDIA Developer Blog — "Scaling Up to One Billion Rows of Data in pandas using RAPIDS cuDF"
- NVIDIA Decision Support Benchmark 3TB, RAPIDS Accelerator for Apache Spark release 23.02

## How to run it

```bash
python3 generate_data.py           # writes pos_data_{small,medium,full_chain}.csv
python3 pipeline.py pos_data_small.csv   # prints timings + top-10 risk ranking
python3 export_dashboard_data.py   # writes dashboard_data.json
```
Then open `stockout_intel_dashboard.html` in a browser — the data is embedded inline, no server required.
