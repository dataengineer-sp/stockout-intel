# Demo video script -- StockOut Intel (target: 2:40)

Record your screen with the dashboard (`app/index.html`) open, plus this repo
and the architecture slide visible when cued. Suggested tool: Loom, OBS, or
QuickTime screen recording -- upload to YouTube (unlisted is fine) or Loom
and paste that link into the submission form.

---

**[0:00-0:20] Hook -- the problem (talking head or voiceover over the dashboard)**

> "Every morning, a regional inventory manager at a retail chain has to decide
> which of tens of thousands of store-SKU combinations need emergency
> replenishment -- before the trucks load at 7 AM. Get it wrong and a store
> runs out of a fast-mover. This is StockOut Intel."

**[0:20-0:55] Show the dashboard (screen recording, cursor-guided)**

- Scroll to the KPI row: point at Critical count, Fleet avg risk, Rows scored.
- Scroll to the Replenishment Manifest: "This is the ranked list the manager
  actually acts on -- risk score, days of supply, projected stockout date."
- Scroll to the Store Floor heatmap: "300 stores at a glance, colored by risk."

**[0:55-1:30] The acceleration story (screen recording, scroll to benchmark section)**

> "The bottleneck is a nightly rolling-window feature computation across tens
> of thousands of independent store-SKU series. Measured on a CPU in this
> project: it scales from 11.6 seconds at 300K rows to 155.7 seconds at 10.8
> million rows -- and a real chain's multi-year history pushes that into
> hours, which doesn't fit an overnight batch window. This is exactly the
> groupby/rolling shape NVIDIA's cuDF.pandas and RAPIDS Accelerator for Spark
> target -- up to 150x reported on comparable workloads, with zero code
> rewrite."

**[1:30-2:05] Architecture (cut to the architecture slide from the deck)**

> "Cloud Storage lands the daily feed. BigQuery is the warehouse. The RAPIDS
> Accelerator for Apache Spark runs the nightly GPU batch. cuDF.pandas
> accelerates the same code in the analyst's notebook. GKE with NVIDIA GPUs
> serves the trained risk model. Looker and the Gemini Enterprise Agent are
> what the manager and the rest of the org actually use."

**[2:05-2:30] Why it matters (back to the dashboard, category breakdown)**

> "The payoff isn't 'faster' for its own sake -- it's the difference between
> scoring risk on 30 days of history because that's all that fits in the
> batch window, and scoring it on years of seasonal history because the
> pipeline finishes in time. That's a better decision, delivered when it's
> still useful."

**[2:30-2:40] Close**

> "That's StockOut Intel -- code, deck, and writeup are linked in the
> submission. Thanks for watching."

---

### Tips
- Keep cursor movement slow and deliberate -- fast scrolling reads as rushed on video.
- If recording voiceover separately, record the screen capture first, then time narration to match.
- Trim dead air in editing -- 2:40 of script leaves buffer under the 3:00 limit.
