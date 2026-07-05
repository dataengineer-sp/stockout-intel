# StockOut Intel

A GPU-accelerated replenishment risk console for retail inventory operations.
Built for the Gen AI Academy APAC Edition hackathon (Google Cloud + NVIDIA track).

**What it does:** every night, scores every store-SKU combination in a retail
chain for stockout risk using rolling sales-velocity features, and lands a
ranked replenishment queue in a dashboard before the morning truck-dispatch
cutoff. See `SUBMISSION.md` for the full writeup, or the deck in
`docs/StockOut_Intel_Submission_Deck.pptx`.

## Repo layout

```
app/index.html            the dashboard itself -- self-contained, data embedded inline
generate_data.py          synthesizes a realistic POS + inventory feed at 3 scales
pipeline.py                feature engineering + risk scoring (plain pandas, cudf.pandas-compatible)
export_dashboard_data.py  runs the pipeline end-to-end, writes dashboard_data.json
dashboard_data.json        the data currently embedded in app/index.html
Dockerfile                  container for Cloud Run deployment (nginx, static file)
SUBMISSION.md              full project writeup, architecture, and cited benchmarks
```

## Run it locally

```bash
pip install pandas numpy
python3 generate_data.py                 # writes pos_data_{small,medium,full_chain}.csv
python3 pipeline.py pos_data_small.csv    # prints timings + top-10 risk ranking
python3 export_dashboard_data.py          # writes dashboard_data.json
```

Then open `app/index.html` directly in a browser -- no server required, the
data is embedded inline.

## Deploy to Cloud Run

```bash
# from the repo root, with gcloud CLI authenticated and a project selected
gcloud run deploy stockout-intel \
  --source . \
  --region asia-southeast1 \
  --allow-unauthenticated
```

`gcloud run deploy --source .` builds the `Dockerfile` in this repo with Cloud
Build and deploys it automatically -- no separate build/push step needed. It
prints a public `*.run.app` URL when it finishes; that URL is what goes in the
submission's Deployment Link field.

If you'd rather use Cloud Console: Cloud Run -> Deploy container -> "Continuously
deploy from a repository" -> point it at this GitHub repo -> it will detect the
Dockerfile automatically.

## Push to GitHub

```bash
git init
git add .
git commit -m "StockOut Intel -- GPU-accelerated replenishment risk console"
git branch -M main
git remote add origin https://github.com/dataengineer-sp/stockout-intel.git
git push -u origin main
```

Make sure the repo is set to **Public** (or grant the judges access) before
submitting the link.

## Production architecture (what this prototype stands in for)

This repo runs the pipeline in plain pandas so it's runnable anywhere with no
GPU required. The intended production stack, detailed in `SUBMISSION.md`:

Cloud Storage -> BigQuery -> RAPIDS Accelerator for Apache Spark (nightly GPU
batch) -> cuDF.pandas (interactive analyst notebook) -> GKE with an NVIDIA GPU
node pool (serving) -> Looker + Gemini Enterprise Agent Platform (decision
surfaces).
