# Predictive CLV capstone: from raw data to a tracked prediction pipeline, with no future data leaking

Nine notebooks, run in order, one pipeline script (`clv_pipeline.py`) that runs the whole project with one
command and logs every run to MLflow, and a dashboard (`dashboard.py`) where anyone can type in a customer and get a
prediction. The only input is `data/Capstone_Data_Complete.xlsx` (plus a small published
reference file in `data/reference/`, used by Week 10 to check its code).

| Order | Notebook | Reads | Writes |
|---|---|---|---|
| 1 | `RFM_Features.ipynb` | `Customers` and `Orders` sheets | `outputs/Capstone_Customers_with_RFM.xlsx`: customers + RFM, labels on a separate sheet |
| 2 | `Engagement_and_Churn.ipynb` | `Events` and `Orders` sheets + the RFM workbook | `outputs/Capstone_Customer_Table.xlsx`: one row per customer with RFM, engagement and `churned`, plus a `Churn rate` sheet |
| 3 | `Week6_EDA.ipynb` | `outputs/Capstone_Customer_Table.xlsx` | 8 charts in `outputs/week6_charts/`, `week6_eda_findings.csv`, `week6_feature_screening.csv` |
| 4 | `Week7_Baseline_Model.ipynb` | `outputs/Capstone_Customer_Table.xlsx` | `week7_baseline_results.csv`, `week7_test_predictions.csv`, `week7_split.csv`, 3 charts in `outputs/week7_charts/` |
| 5 | `Week9_Main_Model.ipynb` | the customer table, `week7_split.csv`, `week7_baseline_results.csv` | `week9_cv_results.csv`, `week9_test_results.csv`, `week9_test_predictions.csv`, 3 charts in `outputs/week9_charts/`, trained models in `models/` |
| 6 | `Week10_Model_Evaluation.ipynb` | the customer table, `week7_split.csv`, the Week 7 and Week 9 test predictions and results, the `Orders` sheet, `data/reference/cdnow_summary.csv` | `week10_scoreboard.csv`, `week10_bootstrap.csv`, `week10_error_by_group.csv`, `week10_probabilistic_predictions.csv`, `week10_probabilistic_parameters.csv`, 5 charts in `outputs/week10_charts/` |
| 7 | `Week11_Customer_Segments.ipynb` | the customer table, `week7_split.csv`, the Week 9 models and predictions, the `Orders` sheet | `week11_customer_segments.csv`, `week11_tier_summary.csv`, `week11_tier_rules.csv`, `Week11_Customer_Segments.xlsx`, 4 charts in `outputs/week11_charts/` |
| 8 | `Week12_Feature_Importance.ipynb` | the customer table, `week7_split.csv`, the Week 9 models and predictions | `week12_feature_importance.csv`, `week12_group_importance.csv`, `week12_drivers_plain_english.csv`, 4 charts in `outputs/week12_charts/` |
| 9 | `Week13_Prediction_Pipeline.ipynb` (runs `clv_pipeline.py`) | `data/Capstone_Data_Complete.xlsx`, and the earlier outputs only to check it reproduces them | `week13_*.csv`, `week13_pipeline_report.md`, `week13_mlflow_run_history.csv`, 2 charts in `outputs/week13_charts/`, `models/production_bundle.joblib`, MLflow history in `mlflow.db` |

Each notebook also has an `.html` copy, already run, to read or submit without Python.

## How to run it in VS Code

1. Unzip the folder. In VS Code, choose **File > Open Folder** and select `capstone-rfm`.
2. Open `RFM_Features.ipynb`, click **Select Kernel** (top right), choose your Python, and click **Run All**.
3. Open `Engagement_and_Churn.ipynb` and click **Run All**. Then do the same for `Week6_EDA.ipynb` and
   `Week7_Baseline_Model.ipynb`, `Week9_Main_Model.ipynb`, `Week10_Model_Evaluation.ipynb`,
   `Week11_Customer_Segments.ipynb`, `Week12_Feature_Importance.ipynb` and `Week13_Prediction_Pipeline.ipynb`.
4. Or run the whole project in one go from a terminal: `python clv_pipeline.py` (see Part 9).
5. Then open the dashboard: `streamlit run dashboard.py` (see Part 11).

The first cell of each notebook installs the libraries it needs (pandas, numpy, openpyxl, matplotlib, and
scikit-learn and joblib for Weeks 7 to 13, scipy for Weeks 10 and 11, and mlflow for Week 13) if they are missing. If it says
"you may need to restart the kernel", click **Restart**, then **Run All** again.

# Part 1: RFM (RFM_Features.ipynb)

## How it avoids future leaking

The cutoff is 28 March 2026. RFM may only use what was known that day.

* **Features** use only orders dated on or before 28 March 2026. The first line of `rfm_features()` removes every
  later order before anything is counted.
* **Labels** (`churned`, future orders, future spend) use only the 180 days after (29 March to 24 September 2026),
  and are saved on their own sheet.
* The undated `Previous Purchases` and `Last Purchase Date` columns (the workbook's `Replaced columns` sheet) are
  not used.

## What the notebook proves

* **Calculated correctly:** a plain loop over all 67,404 orders, plus an Excel-style `RANK.EQ` recount of the
  1-5 scores, matches all 3,444 customers. Customer 67 is also worked through by hand.
* **No leaking:** deleting every future order, or adding 100 fake $99,999 future orders, leaves every feature
  identical, while the labels do change. For contrast, it shows that without the date filter 51% of customers would
  get a different R or F, and those values would give away who churns.

## The output: outputs/Capstone_Customers_with_RFM.xlsx

| Sheet | What it is |
|---|---|
| `Customers + RFM` | All 19 `Customers` columns, then `snapshot_date`, `last_order_date`, `recency_days` (R), `frequency` (F), `monetary_total` (M), `avg_order_value`, `tenure_days`, `orders_last_90d`, `spend_last_90d`, `R_Score`, `F_Score`, `M_Score`, `RFM_Segment`, `RFM_Total`, `RFM_Group`. 3,444 rows, one per customer. |
| `Labels (next 180 days)` | `future_orders_180d`, `future_spend_180d`, `churned` (49.3% churned) |
| `Column guide` | What every column means and which data it uses |
| `Checks` | The rubric checks and leakage tests, all PASS |
| `About` | Cutoff, windows, scoring and group rules |

Scores are 1 to 5 (5 = best), the same as Excel's `=CEILING(RANK.EQ(x, range, order) / COUNT(range) * 5, 1)`, so
customers with the same value always get the same score. `RFM_Group` names each R and F score combination
(Champions, Loyal, New or promising, Needs attention, At risk, Lost).

Also in `outputs/`: `customers_with_rfm.csv` (the main sheet as CSV) and `rfm_group_churn.png` (churn by group).

# Part 2: Engagement and churn (Engagement_and_Churn.ipynb)

## Engagement features

11 features per customer from the `Events` sheet, using only events on or before 28 March 2026:

* **Last 90 days (29 Dec 2025 to 28 Mar 2026):** `sessions_90d`, `avg_session_minutes`, `page_views_90d`,
  `cart_abandons_90d`, `wishlist_adds_90d`, `support_tickets_90d`, `emails_received_90d`, `email_open_rate`,
  `email_click_rate`.
* **`days_since_last_session`:** looks back to the start of tracking (1 July 2025). 271 means no session since then.
* **`session_trend`:** sessions in the last 90 days vs the 90 days before (above 1 = more active lately).

The 110,911 events after the cutoff are never used. The old undated engagement columns (the workbook's
`Replaced columns` sheet) are not used either.

## What the notebook proves

* **Correct:** a plain-loop recount matches all 3,444 customers, and customer 42 is checked by hand.
* **No leaking:** deleting every future event, or adding 300 fake future events, leaves every feature identical. A
  version without the date filter would change for 90 customers, so the test can catch a leak.
* **Joined, one row per customer (Week 5 rubric):** engagement is joined to the RFM table (built from the orders) on
  `Customer ID` with `validate="one_to_one"`. There are 3,444 rows before and after, Customer ID is unique, nothing
  is blank and the RFM values are unchanged.

## Churn rate

`churned` = 1 if the customer placed no order in the 180 days after the cutoff (29 March to 24 September 2026).
Churn rate = churned customers / all customers = the average of the `churned` column (`=AVERAGE(...)` in Excel).

**Churn rate: 1,698 / 3,444 = 49.3%.** The label is recounted from the `Orders` sheet and matches every customer.

| Group | Churn rate |
|---|---|
| No website session in the 90 days before the cutoff (1,046 customers) | 93.9% |
| 1-5 sessions | 52.7% |
| 6-15 sessions | 7.8% |
| Last session within a week of the cutoff | 10.6% |
| Champions (RFM group) | 4.9% |
| Lost (RFM group) | 92.8% |
| Subscribers / non-subscribers | 43.4% / 51.5% |

## The output: outputs/Capstone_Customer_Table.xlsx

| Sheet | What it is |
|---|---|
| `Customer table` | 3,444 rows x 48 columns: the customer columns, RFM, the 11 engagement features, then `future_orders_180d`, `future_spend_180d` and `churned` last (orange headers = outcomes, not features) |
| `Churn rate` | Overall churn rate and breakdowns by RFM group, sessions, days since last session, email open rate and subscription |
| `Column guide` | What every column means and which data it uses |
| `Checks` | Every check and test, all PASS |
| `About` | Cutoff, windows and fill rules |

Also in `outputs/`: `customer_table.csv` and `churn_by_engagement.png`.

**About the data:** the orders and events were simulated from the cleaned customers (the proposal's fallback,
Section 5), so the churn patterns partly reflect the simulation's rules. Say so in the report.

# Part 3: EDA and charts (Week6_EDA.ipynb)

Rubric: **charts are labeled** and **charts reveal a useful pattern**. Every chart has a title that states its
takeaway, a subtitle naming the data, a title on every panel, both axes labeled with units, and a legend wherever
two or more series appear; the notebook checks this automatically. After each chart it prints the pattern (with
numbers) and what it means for the models.

| Chart | Pattern |
|---|---|
| `01_future_spend.png` | 49% of customers spend $0 in the next 180 days; the top 20% bring 81% of revenue |
| `02_rfm_distributions.png` | Recency, frequency and spend are skewed (medians 92 days, 7 orders, $415); 277 customers sit at the data's first day |
| `03_rfm_scores_vs_outcomes.png` | Churn falls from 98% (R = 1) to 4% (R = 5); every score lines up with future spend |
| `04_feature_screening_auc.png` | Recent activity separates churners best (recency AUC 0.94); age and average order value carry no signal |
| `05_feature_correlations.png` | 18 feature pairs correlate at 0.70+ (sessions and page views 0.99), so read importance by group |
| `06_profile_vs_churn.png` | Stated buying frequency matters most among profile fields (19% vs 83% churn); age makes no difference |
| `07_engagement_signals.png` | Abandoned carts and wishlist adds are interest signals: 5% churn with 4+ carts vs 66% with none |
| `08_rfm_groups_value.png` | Champions are 26% of customers but bring 71% of next-6-month revenue |

The notebook also checks which profile fields differ by more than chance (by shuffling the churn labels 200
times), shows that a leaky version of recency would score a perfect AUC of 1.00 while no real feature does, and
ends with what this means for the Week 7 baseline.

**About the data:** the orders and events are simulated, so these patterns are cleaner and stronger than real
customer data would show. Say so in the report.

# Part 4: Baseline models (Week7_Baseline_Model.ipynb)

Rubric: **model runs successfully** and **at least one accuracy metric reported**.

Customers are split 70/30 into a training set (2,410) and a test set (1,034), stratified so both have the same churn
rate, with a fixed seed. The split is saved in `outputs/week7_split.csv` so the Week 9 model is tested on the same
customers. Every metric below is on the test set.

**Churn**

| Baseline | Accuracy | Precision | Recall | ROC AUC |
|---|---|---|---|---|
| B0. Everyone stays | 50.7% | - | 0% | 0.50 |
| B1. Recency rule: churn if no order in 126 days (threshold learned on the training set) | 86.2% | 88.5% | 82.7% | 0.937 |
| B2. Logistic regression on log R, F, M | 86.2% | 85.4% | 86.9% | 0.936 |

**Future spend (next 180 days)**

| Baseline | MAE | RMSE | Rank correlation | Top-20% revenue capture |
|---|---|---|---|---|
| S0. Training average for everyone | $447 | $754 | - | about 20% (random) |
| S1. Same pace as the last 90 days (spend_last_90d x 2) | $182 | $406 | 0.83 | 75% |
| S2. Lifetime pace | $219 | $440 | 0.73 | 75% |
| S3. Linear regression on R, F, M and last-90-day spend | $193 | $403 | 0.82 | 75% |

Perfect foresight would put 82% of revenue in the top 20%.

**Scores the main model must beat:** churn accuracy 86.2% / AUC 0.937 (recency rule); spend MAE $182 / top-20%
capture 75% (same pace as the last 90 days). The logistic regression's weights show recency doing almost all the
work, as the Week 6 EDA predicted. A hand recount from the saved predictions, without scikit-learn, gives the same
numbers.

# Part 5: Main model (Week9_Main_Model.ipynb)

Rubric: **train/test split done correctly** and **code is in GitHub**.

**The split.** The notebook reuses Week 7's split (`outputs/week7_split.csv`): 2,410 training and 1,034 test
customers. It checks automatically that the split re-creates exactly from seed 42, that no customer is in both sets,
and that both have the same churn rate (49.3%). Every choice (feature sets, model type, settings and the spend
approach) is made with 5-fold cross-validation inside the training set, with preprocessing fitted inside each fold.
The test set is scored once, at the end, and the code refuses a second look.

**Inputs.** 31 leak-free features: 7 purchase history, 11 engagement and 13 profile. The RFM scores and groups are
left out because they rank customers against all 3,444 customers, test set included.

**What cross-validation on the training set showed**

* Engagement features add the most: AUC 0.934 with purchase history only, 0.968 with engagement added; the profile
  adds little on top.
* Churn model: tuned gradient boosting (AUC 0.969) narrowly beats default gradient boosting (0.968), random forest
  (0.966) and logistic regression (0.956). Best settings: learning rate 0.03, 200 trees, 7 leaves, at least 20
  customers per leaf.
* Future spend: four approaches (gradient boosting with squared-error or Poisson loss, random forest, and a two-part
  "chance of buying x amount" model) are within about 5% of each other, and all cut the baseline's MAE by 15% to
  19%. A fixed rule (lowest MAE and RMSE together) picks random forest; on older library versions the Poisson model
  can edge ahead instead, with near-identical test results.

**Test set (1,034 customers, scored once)**

| Metric | Week 7 best baseline | Week 9 main model |
|---|---|---|
| Churn accuracy | 86.2% | **89.3%** |
| Churn precision / recall | 88.5% / 82.7% | **89.7% / 88.4%** |
| Churn ROC AUC | 0.937 | **0.966** |
| Spend MAE | $182 | **$160** |
| Spend RMSE | $406 | **$375** |
| Spend rank correlation | 0.828 | **0.863** |
| Revenue in the predicted top 20% | 75.4% | **77.1%** |

The main model is better on all nine metrics. Exact numbers can differ slightly with other library versions.

## Put the code on GitHub

`.gitignore` keeps out `models/` (rebuilt by the notebook), checkpoints and virtual environments. Everything else
(about 40 files, the largest under 10 MB) goes on GitHub.

1. On github.com, click **New repository**, name it (for example `clv-capstone`), leave "Add a README" unticked,
   and click **Create repository**.
2. In VS Code, open this folder, choose **Terminal > New Terminal**, and run (replace `YOUR-USERNAME`):
   ```
   git init
   git add .
   git commit -m "CLV capstone: Weeks 4-9 notebooks, data and results"
   git branch -M main
   git remote add origin https://github.com/YOUR-USERNAME/clv-capstone.git
   git push -u origin main
   ```
3. Refresh the GitHub page. The notebooks open there with their charts and tables.

If Git asks who you are, run `git config --global user.name "Your Name"` and
`git config --global user.email "you@example.com"` once, then repeat the commit. If the push asks for a password, use
the GitHub sign-in that VS Code offers, or a personal access token.

To add later weeks to the repository after the first push, run `git add .`, then
`git commit -m "Week 11: customer segments"` and `git push`.

# Part 6: Model evaluation (Week10_Model_Evaluation.ipynb)

Rubric: **main model compared to baseline** and **more than one metric used**.

The notebook reads the saved Week 7 and Week 9 test predictions (nothing is retrained) and adds the **probabilistic
benchmark** from the proposal: **BG/NBD** (Fader, Hardie & Lee 2005) for the number of purchases and the chance of
none, and **Gamma-Gamma** (Fader & Hardie 2013) for the value of each purchase. Both are written from the papers
(the `lifetimes` library no longer runs on current pandas) and reproduce the published CDNOW results exactly:
r 0.243, alpha 4.414, a 0.793, b 2.426, log-likelihood -9,582.4; Gamma-Gamma p 6.25, q 3.74, gamma 15.45. They are
fitted on the training customers only, from orders up to the cutoff.

**Test set, 12 metrics (best in bold):**

| Churn | B1 recency rule | B2 logistic | P1 BG/NBD | Main model |
|---|---|---|---|---|
| Accuracy | 86.2% | 86.2% | 87.5% | **89.3%** |
| F1 | 85.5% | 86.1% | 87.0% | **89.0%** |
| ROC AUC | 0.937 | 0.936 | 0.949 | **0.966** |
| PR AUC | 0.933 | 0.929 | 0.952 | **0.970** |
| Brier score (lower is better) | n/a | 0.099 | 0.090 | **0.072** |

| Future spend | S1 last-90-day pace | S3 linear regression | P2 BG/NBD x Gamma-Gamma | Main model |
|---|---|---|---|---|
| MAE | $182 | $193 | **$153** | $160 |
| RMSE | $406 | $403 | **$349** | $375 |
| Rank correlation | 0.828 | 0.818 | 0.839 | **0.863** |
| Top-20% revenue capture | 75.4% | 75.4% | 76.2% | **77.1%** |
| Total bias | +6.6% | -4.1% | -5.2% | **-2.4%** |

**Paired bootstrap (2,000 redraws, 95% intervals).** Against the best Week 7 baselines, the main model is clearly
better on accuracy, F1, AUC, MAE, rank correlation and top-20% capture; RMSE is too noisy to separate. Against the
probabilistic benchmark it is clearly better on F1, AUC, Brier score and rank correlation, and **no metric clearly
favours the benchmark**: its lower MAE and RMSE are within noise. The simulator generates purchases the way BG/NBD
and Gamma-Gamma assume, which gives them a home advantage on dollar amounts; the notebook says so.

**Where the model is wrong.** Churn mistakes concentrate in the "Needs attention" group; the 59 missed churners looked
active at the cutoff. Dollar misses are largest for Champions: the 5% largest misses are 42% of all dollar error.

**Churn cut-off.** A table shows the trade-off: at 0.3 the model catches 93.7% of churners with 83 stayers wrongly
flagged; at 0.7, 82.2% with 23.

# Part 7: Customer segments (Week11_Customer_Segments.ipynb)

Rubric: **high/medium/low groups created** and **groupings are explained, not arbitrary**.

**A predicted CLV for every customer.** Test customers keep their Week 9 predictions. Training customers get
out-of-fold predictions (each scored by a copy of the model trained on the other four fifths), so no customer is
scored by a model that saw them.

**The tiers.** Each cut-off follows a stated rule, set from the training customers' predictions only:

| Tier | Rule | Predicted 6-month CLV | Customers |
|---|---|---|---|
| High | The smallest group that makes up 80% of predicted revenue (Pareto / ABC analysis) | $463 or more | 811 (24%) |
| Medium | Expected to buy again, but below the High cut-off | $53.80 to $463 | 1,022 (30%) |
| Low | Predicted to spend less than one typical order (the median order value, $53.80) | under $53.80 | 1,611 (47%) |

**Why these lines and not others.** Fixed 20/30/50 percentages give similar groups but no reason for the lines;
k-means clustering gives lopsided groups (6% High on dollars, 40% High on a log scale). Moving the cut-offs (High at
75/80/85% of revenue, Low at $30 / $53.80 / $90) never changes the order of the tiers.

**Checked against what customers really did (test set, 1,034 customers):**

| Tier | Share of customers | Share of actual revenue | Actual avg 6-month spend | Actual churn |
|---|---|---|---|---|
| High | 23% | 80% | $1,283 | 2% |
| Medium | 30% | 18% | $220 | 21% |
| Low | 47% | 1% | $8.79 | 90% |

Kruskal-Wallis test across tiers: p < 0.001. Predicted and actual averages agree within each tier and each decile.

**Actions.** Protect (High), Grow (Medium), Retain now (High or Medium with churn probability 0.5 or more: 94
customers) and Monitor (Low). `week11_tier_rules.csv` keeps the two dollar cut-offs for the Week 14 dashboard.

With older library versions, Week 9 picks the Poisson spend model; the tiers come out slightly different (High $468
or more) and its predicted dollar amounts run below actual spend, which the notebook flags as a quality note. The
rubric checks pass either way.

# Part 8: What drives CLV? (Week12_Feature_Importance.ipynb)

Rubric: **top drivers of CLV identified** and **findings explained in plain business terms**.

**Method.** Permutation importance on the 1,034 unseen test customers: shuffle one input, see how much worse the model
gets, repeat 20 times. For CLV the score is extra dollars of average error; for churn, lost AUC. Related inputs are
also shuffled together as groups, and partial dependence shows which way each driver pushes.

**Top drivers of predicted CLV** (extra average error per customer when the input is scrambled; the model's own MAE is
$160):

| Driver | Importance | Direction | Typical effect (25th to 75th percentile) |
|---|---|---|---|
| Spend in the last 90 days | $167 | higher, higher CLV | +$116 ($0 to $232) |
| Pages viewed in the last 90 days | $34 | higher, higher CLV | +$93 (0 to 33 pages) |
| Days since last site visit | $14 | longer, lower CLV | -$93 (5 to 123 days) |
| Site visits in the last 90 days | $11 | higher, higher CLV | +$46 (0 to 9 visits) |
| Days since last order | $10 | longer, lower CLV | -$36 (12 to 525 days) |

**By theme:** recent buying makes up about 61% of the CLV model's importance and website activity about 31%;
profile facts (age, gender, size) about 1%. For churn, days since the last order is the strongest single signal and
website activity the strongest theme. A second round of shuffles gives the same top three (rank correlation 0.99).

**In plain words:** a customer's next six months look most like their last three. Watch recent spend and site
visits, and act as soon as they fall. Importance describes what the model relies on, not cause and effect: the
suggested actions are ideas to test.

# Part 9: The prediction pipeline and MLflow (clv_pipeline.py, Week13_Prediction_Pipeline.ipynb)

Rubric: **pipeline runs start-to-finish without manual fixes** and **MLflow shows run history**.

```
pip install mlflow                 # once
python clv_pipeline.py             # full run: about 1.5 to 3 minutes
python clv_pipeline.py --quick     # reuses the last full run's model choices, read back from MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001     # then open http://127.0.0.1:5001
```

Port 5001 is used because Macs reserve port 5000 for AirPlay Receiver.

In the MLflow page, click **Model training** (top left; MLflow 3 opens on a GenAI page by default), open the
experiment **CLV capstone pipeline**, then **Runs**. Click **+** next to a full run to see its eight candidate models.

**The eight steps:** load and validate the raw Excel file; build the leak-free customer table; split 70/30; choose and
tune the models by 5-fold cross-validation (each candidate is a nested MLflow run); train and score the test set once;
set the value tiers; refit on all 3,444 labelled customers and score every customer as of 24 Sep 2026, the latest
date in the data; save the results and `models/production_bundle.joblib` (for the Week 14 dashboard), and log
everything to MLflow (20 settings, 32 metrics, result files and both models).

**Self-checks in every run** (the run fails with exit code 1 if one fails): no data after the cutoff changes any
feature; the customer table is identical to the Weeks 4-5 notebooks; the split is identical to Week 7; the test
results are identical to Week 9 (AUC 0.966, MAE $160); the tier cut-offs are identical to Week 11; the main model beats
the baselines; the saved bundle reloads and predicts.

**One subtle point:** the split's customers are put back into customer-table order before cross-validation. Row order
decides which customers share a fold, and with a different order the near-tied candidates can swap places.

**Today's scores (as of 24 Sep 2026):** 668 customers to protect (79% of predicted revenue), 855 to grow, 86 to retain
now, 1,835 to monitor.

`mlflow.db`, `mlartifacts/` and `models/` are not in GitHub (they are rebuilt by running the pipeline);
`outputs/week13_mlflow_run_history.csv` keeps a copy of the run history.

# Part 10: Tracing each prediction with MLflow (clv_scoring.py)

`clv_scoring.py` is the application's prediction entry point (the Week 14 dashboard calls `score_customer()`).
Every prediction is recorded as an **MLflow trace**, following the MLflow tracing skill's practices
([mlflow/skills](https://github.com/mlflow/skills), `mlflow-trace-instrumentation`):

```
score_customer              CHAIN  inputs given, inputs filled with typical values, the full model input, the answer
├── load_production_bundle  TASK   reads models/production_bundle.joblib (first call only, then kept in memory)
├── predict_churn           TASK   churn model -> probability of no order in the next 180 days
├── predict_clv             TASK   spend model -> predicted 6-month CLV
└── assign_tier_and_action  TASK   Week 11 tier rules + churn cut-off -> tier and recommended action
```

Each trace also gets readable request and response previews and the tags `app`, `source` (`cli` or `dashboard`)
and `customer_id`.

**Where traces go** comes from the environment, so no login details are stored in the code: `MLFLOW_TRACKING_URI`
(default `http://127.0.0.1:5001`) and `MLFLOW_EXPERIMENT_ID` (default `1`, the **CLV capstone pipeline** experiment
that `clv_pipeline.py` creates, so the pipeline's runs and the prediction traces sit together). The script
never creates an experiment; if the one given doesn't exist it stops with an error. A server that needs a login reads
`MLFLOW_TRACKING_USERNAME` / `MLFLOW_TRACKING_PASSWORD` (or `MLFLOW_TRACKING_TOKEN`) from the environment.

```
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001     # terminal 1: the tracking server
python clv_scoring.py --verify                                    # terminal 2: one traced prediction, read back
python clv_scoring.py --json '{"recency_days": 200, "spend_last_90d": 0}' --customer-id test-2 --verify
```

`--verify` reads the trace back from the server and confirms it is stored in the right experiment with all five spans.
To see it: open http://127.0.0.1:5001, open the **CLV capstone pipeline** experiment and its **Traces** tab. Run
the pipeline first: it creates the experiment and the model bundle the script needs.

Tracing is configured only when the script starts (`configure_tracing()`), never on import, so importing
`clv_scoring` doesn't change where `clv_pipeline.py` logs its runs.

# Part 11: The dashboard (dashboard.py)

Rubric: **a user can enter customer data** and **the dashboard returns a prediction**.

```
pip install -r requirements.txt                                    # once: adds streamlit
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001      # terminal 1 (optional: keeps a trace of every prediction)
streamlit run dashboard.py                                         # terminal 2, then open http://localhost:8501
```

The dashboard needs `models/production_bundle.joblib`, so run `python clv_pipeline.py` first if `models/` is empty.
Stop it with **Ctrl+C** in its terminal. Screenshots are in `outputs/week14_screenshots/`.

**Score a customer** (the rubric item). Start from a typical customer, or pick any of the 3,444 existing customers and
the form fills in their data as of 24 Sep 2026. Change any field and press **Predict**. The dashboard returns:

* the **predicted spend over the next 6 months** (6-month CLV), the **chance of no order** in that time, the **value
  tier** and the **recommended action**, with a one-line reason;
* **what drives this prediction**: each input is set back to a typical value, one at a time, to show how much it moves
  this customer's predicted spend or chance of no order;
* **where the customer sits** on a value-against-risk map of every customer, with the action rules drawn as lines;
* the exact 31 model inputs and a link that opens this prediction's trace in MLflow.

Press **Predict** again after changing something and the cards show the change from the previous prediction, which
makes "what if?" questions quick (for example: what if this customer visited the site again tomorrow?).

**All customers.** Totals for today's scores, predicted spend by action, the value-against-risk map, and a customer
list filtered by action and tier with a CSV download (it opens on the **Retain now** list: the retention team's call
list). **How it works.** The steps, the test-set accuracy against the simple baselines, the tier and action rules, the
top drivers from Week 12, and the limits.

**Choices worth explaining:**

* **People type what they know; the dashboard works out the rest** with the pipeline's own formulas: average order
  value from total spent and orders, the visit trend from visits in this and the previous 90 days, email open and click
  rates from counts. 30 form fields become the model's 31 inputs.
* **Impossible combinations are refused** with a message saying what to fix (for example, an order in the last 90
  days when the last order was 120 days ago). Every one of the 3,444 real customers passes these checks.
* **Inputs beyond the training range are flagged.** The models learned from customers as of 28 Mar 2026; tree models
  treat a larger value like the largest one they saw.
* **Looked-up customers get exactly the pipeline's score**: their data is rebuilt with `clv_pipeline.py`'s own
  `build_customer_table`, and the tests check all 3,444 customers against `week13_customer_scores_current.csv`.
* **Every prediction is an MLflow trace** in experiment 1 (the Part 10 traces, tagged `source = dashboard`). If the
  MLflow server isn't running, the dashboard still works; the sidebar says tracing is off and has a **Try again**
  button.
* **The "what drives it" chart is a what-if, not a cause.** Inputs interact, so the bars don't add up to the total.

**Files:** `dashboard.py` (the screens), `dashboard_logic.py` (the rules, with no Streamlit code so they can be tested),
`.streamlit/config.toml` (light theme, no usage statistics, no first-run email prompt), `tests/test_dashboard.py`.

**Tests:** `python -m pytest tests -q` runs 22 checks in about a minute: the form-to-model conversion is exact for
every customer, impossible inputs are refused, all 3,444 looked-up scores match the pipeline, the dashboard predicts
for a new and an existing customer and works without MLflow, and (when the MLflow server is running) a dashboard
prediction is stored as a trace in experiment 1 with all its spans.

**A two-minute demo:** pick **An existing customer**, choose **Customer 1163** (High tier, Retain now) and press
Predict: about $1,053 predicted, a 73% chance of no order, so the retention budget goes here first. Change **Days since
last site visit** to 1 and press Predict again to show the what-if. Open **All customers** to show the Retain now list
and its download. Finish with **See the traces** in the sidebar to show the prediction recorded in MLflow.
