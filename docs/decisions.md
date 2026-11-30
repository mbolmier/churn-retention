# Decision log

Each decision: what was chosen, the rejected alternatives, and why. The most recent are at the bottom.

## D-001 — Environment management: uv, Python 3.12, versioned `uv.lock`

- **Decision.** uv manages Python and the dependencies. Python is pinned to 3.12 (`.python-version`, `requires-python = ">=3.12,<3.13"`). The `uv.lock` file is versioned and CI runs `uv sync --locked`, which fails if the lock is out of date.
- **Alternatives.** pip + `requirements.txt`, Poetry, conda.
- **Why.** uv installs in a few seconds, and a single tool manages both the Python version and the libraries. The lock guarantees that CI, the demo and my machine use exactly the same versions. Python 3.12 because LightGBM and SHAP are not yet reliable on 3.15.

## D-002 — `src/` layout and `churn` package

- **Decision.** The code lives in `src/churn/` and is installed as a package; the tests (`tests/`) import `churn` like any other library.
- **Alternatives.** Flat scripts at the root, notebooks.
- **Why.** With `src/`, a test cannot pass "by accident" by importing a file from the current folder: it tests the package as actually installed. The same functions then serve the pipeline, the API and the app, without copy-pasting.

## D-003 — Quality: ruff and pytest

- **Decision.** ruff does both linting and formatting (rules E, F, I, B, UP, SIM; 100-character lines). pytest runs the tests.
- **Alternatives.** flake8 + black + isort (three tools for the same job), pylint.
- **Why.** A single, very fast tool that covers common errors, import order and likely bugs. The chosen rules catch real problems without drowning the code in warnings.

## D-004 — GitHub Actions CI on every PR and on `main`

- **Decision.** On every PR and every push to `main`: locked install, `ruff check`, `ruff format --check`, `pytest`. The Docker build will be added in step 8.
- **Alternatives.** Pre-commit hooks only, CI on `main` only.
- **Why.** A PR is merged only if everything is green, which keeps `main` from breaking. A local hook is easy to bypass; CI is not.
- **Note.** Third-party actions (here `astral-sh/setup-uv`) are pinned to a commit SHA, with the version in a comment: a tag can be moved to different code, a SHA cannot. Actions maintained by GitHub (`actions/checkout`) keep their major tag.

## D-005 — One branch and one PR per step

- **Decision.** Each step of the plan is developed on its own branch, opened as a PR, reviewed, then merged into `main`.
- **Alternatives.** Direct commits to `main`.
- **Why.** CI validates each step before it is merged, each diff is reviewed before it enters `main`, and the GitHub history shows a step-by-step approach.

## D-006 — "ELT" ingestion: no row filtered before dbt

- **Decision.** Ingestion downloads the zip if it is missing, reads both sheets, renames the columns and sets the types. It neither deletes nor corrects any row. All the cleaning will be done in SQL, in dbt (step 4).
- **Alternatives.** Cleaning directly in pandas during ingestion (an "ETL" approach).
- **Why.** The raw data stays intact: the audit measures what was actually published, and each cleaning rule is written only once, in versioned and tested SQL. If a rule changes, dbt is rerun without reading the Excel file again.

## D-007 — Parquet cache, then the raw table `raw.online_retail` in DuckDB

- **Decision.** The xlsx (≈ 33 s to read) is read only once and cached in `data/interim/online_retail_ii.parquet` (11 MB). DuckDB then rebuilds the `raw.online_retail` table from this file in under a second. `--rebuild` forces the Excel file to be read again. The download goes through a temporary file, renamed only if it really is a zip.
- **Alternatives.** Reading the Excel file every time; reading it directly with DuckDB's Excel extension; a server database (PostgreSQL).
- **Why.** Parquet is columnar, typed and compressed: it is the standard exchange format in data work. DuckDB is a serverless analytical SQL engine in a single file, which is plenty for a million rows. Reading the Excel file with pandas makes it possible to force the types column by column; DuckDB's automatic type inference would have been risky on mixed columns.

## D-008 — Types and row traceability

- **Decision.** `invoice` and `stock_code` are stored as text, `customer_id` as a nullable integer, `invoice_date` as a timestamp. Each row keeps `source_sheet` and `source_row`, its row number in the Excel file.
- **Alternatives.** Letting pandas guess the types.
- **Why.** Invoices and codes mix digits and letters (`C489449`, `85123A`). Guessed as a number, `489434` would become `489434.0`, and the `C` prefix of cancellations would break the column. The two traceability columns make it possible to trace any row back to the file, and to prove that the period duplicated across the two sheets is an exact copy.

## D-009 — Quality audit written as code, versioned report

- **Decision.** `uv run python -m churn.audit` runs SQL checks (duplicates, sheet overlap, missing values, cancellations, non-product codes, price and quantity anomalies) and writes `docs/data_audit.md`. Each check is tested on a small synthetic file in which each pitfall appears once.
- **Alternatives.** An exploration notebook.
- **Why.** The report is regenerated with one command, and its figures justify each cleaning rule of step 4. A notebook cannot be tested and goes stale as soon as the data changes.

## D-010 — Churn definition: N = 90 days, active customers, new customers kept (business decision)

- **Decision.** At a cutoff date, the **active** customers are scored: those who bought at least once in the previous 90 days (population B). A customer has **churned** (churn = 1) if they buy nothing in the 90 days after the cutoff. A purchase = a day with at least one sales line for a product; a later cancellation does not erase it. New customers (a single purchase day in the 180 days before the cutoff, see D-014) stay in the population; their metrics will also be published separately.
- **Alternatives.** N = 60 days (41% of "churned" customers buy again within the following 90 days: too many false departures), N = 120 (only 7 training cutoffs), N = 180 (1 training cutoff). Population A, all buyers of the last 12 months: a churn rate of 55-66%, because many are already dormant. Excluding one-purchase buyers.
- **Why.** 81% of returns happen within 90 days, and a quarter is a natural buying cycle in B2B. Scoring active customers makes it possible to predict a real switch from active to inactive, where a retention action can still make a difference; dormant customers are a matter for a win-back campaign. A new customer's second purchase is a classic lever: it is not excluded. Accepted limitation: about 31% of the customers labelled churned buy again in the following quarter. Non-contractual churn is never final; what is predicted is "inactive next quarter".

## D-011 — Monthly cutoffs in three roles: training, validation, test

- **Decision.** Cutoffs on the 1st of each month from 2010-06-01. Test: the last cutoff whose 90-day window fits in the data (2011-09-01). Validation: the last cutoff whose window ends before the test (2011-06-01). Training: the cutoffs whose window ends before validation (10 cutoffs, from 2010-06-01 to 2011-03-01). The cutoffs in between, whose window would overlap the next one, are discarded.
- **Alternatives.** Starting from 2010-12-01 (one year of history, but 4 training cutoffs and none before Christmas). No validation cutoff. Random or customer-grouped cross-validation.
- **Why.** Churn is highly seasonal (31% in September 2010 against 58% in December, training cutoffs only): training must contain the season of the test, which starting in June 2010 provides. Validation is used to tune early stopping, calibration and thresholds without ever touching the test. With overlapping windows, any random validation would let the model see purchases that make up another example's label. The trade-off: the first cutoffs only have six months of history, so the features use windows of at most 180 days.

## D-012 — Cleaning rules (model `stg_transactions`)

- **Decision.** Starting from the 1,067,371 raw rows, the following rules are applied, in order:
  - removal of exact copies: the period duplicated across the two sheets (22,523 rows) and repeats within a single sheet (11,812);
  - rows without a Customer ID removed;
  - "A" adjustment invoices removed;
  - non-product codes removed (POST, M, bank charges…);
  - zero or negative prices removed;
  - quantity consistent with the invoice type: positive for a sale, negative for a cancellation.

  794,163 rows remain, including 17,586 cancellation rows that are kept.
- **Alternatives.** Keeping the duplicates within a sheet (they could be genuinely repeated rows); removing cancellations; keeping shipping costs in revenue.
- **Why.** Each rule applies row by row, without any computation over a customer's history, so none of them lets future information in. Churn is defined per customer: a row without a customer is unusable (that is 15% of revenue, a limitation of the project). Duplicates within a sheet are only 1.1% of rows and look like double exports, so they are removed. Cancellations are kept for the features (cancellation rate), at their own date. Fees and adjustments say nothing about buying behaviour.

## D-013 — Layered dbt pipeline, separate features and labels, "time travel" test

- **Decision.** The dbt pipeline is organised in three layers:
  - `staging`: `stg_transactions`, the cleaning;
  - `intermediate`: `int_purchase_days` (purchase days), `int_cutoffs` (cutoffs and roles), `int_customer_cutoffs` (population);
  - `marts`: `customer_features`, `churn_labels` and `churn_dataset` (the join of the two, the only table that training reads).

  The cutoffs are parameterised by dbt variables: N, first cutoff, end of the data. A "score" cutoff on 2011-12-10, with no label, puts the demo through the same pipeline as training. The features use 30-, 90- and 180-day windows:
  - recency, tenure and number of purchase days;
  - invoices, revenue, average basket and distinct products;
  - cancellations;
  - average gap between purchases and overdue ratio (recency / average gap);
  - country and month of the cutoff.
- **Alternatives.** Features in pandas; a single query for the features and the label; cutoffs derived from the data.
- **Why.**
  - **Separating features and labels.** `customer_features` only reads the transactions before the cutoff (a single join line guarantees it); `churn_labels` only reads the window that follows. The separation is visible in the code.
  - **dbt tests.** They check uniqueness, the cutoff roles, the absence of any purchase after the cutoff in the features, and that labels are present everywhere except at the scoring cutoff.
  - **pytest tests on synthetic data.** They check that the SQL exactly reproduces the pandas analysis of step 3, and on the real data the 12 cutoffs match. The "time travel" test recomputes the features of a cutoff on data truncated just before it, and they must be identical. Both tests (the dbt test and the time travel test) were checked by deliberately introducing two leaks: a feature that sees future purchases, then future cancellations.

## D-014 — Fix after review: every feature looks back 180 days at most

- **Decision.** The features that used the full history before the cutoff are brought down to 180 days:
  - tenure becomes `tenure_days_capped`, capped at 180 days;
  - the "single purchase" status, the average gap between purchases and the overdue ratio are computed over 180 days;
  - the total number of purchase days is removed (`n_purchase_days_180d` replaces it).

  A "new customer" is therefore a customer with a single purchase day in the 180 days before the cutoff.
- **Alternatives.** Keeping the full history; moving the first cutoff later, to December 2010, to have a year of history everywhere (D-011 rejected that option).
- **Why.** The data starts on 2009-12-01: the first cutoff sees only 182 days of history, the test 639. With the full history, the maximum tenure went from 182 days (first cutoff) to 639 (test), and the share of "one-time" customers from 36% to 12%. This was not leakage but drift: a tree model cannot extrapolate beyond the values seen in training, and customers dating from before December 2009 wrongly looked new. After the fix, the share of one-time customers is 34% in training, 40% in validation and 33% in test.

  The review also showed that the "time travel" test covered neither rows dated exactly on a cutoff day, nor a change of country, nor several products. The synthetic dataset now contains them. Two deliberate leaks, a cancellation on the cutoff day and a country taken from the full history, are now detected.

## D-015 — Model features: an explicit list, `cutoff_month` tested separately

- **Decision.** The model reads 18 behaviour columns from `marts.churn_dataset`, listed one by one in `churn.modeling.BEHAVIOUR_FEATURES`:
  - recency, capped tenure and "single purchase" status;
  - purchase days over 30, 90 and 180 days, invoices over 90 and 180 days;
  - revenue over 90 and 180 days, average basket, distinct products;
  - cancellations (count, amount, rate);
  - average gap between purchases, overdue ratio;
  - UK customer or not.

  Excluded: `customer_id`, `cutoff_date`, `split`, `last_purchase_day` (a date, which identifies the cutoff), `last_country` (text, replaced by `is_uk`) and of course `churned`. A test checks that the two lists do not overlap. Booleans become 0/1. The average gap and the overdue ratio are empty for single-purchase customers (and only for them): LightGBM handles these empty values, the logistic regression replaces them with the training median, and `is_one_time_buyer` already tells the model they were missing. `cutoff_month` is evaluated with and without, on validation; it is kept only if it improves the validation PR-AUC.
- **Alternatives.** Taking every column except a denylist (`select *`); encoding the country (37 values, many of them very rare); keeping `cutoff_month` by default.
- **Why.** An allowlist lets no new column in by accident if the dbt pipeline changes. Within a cutoff, `cutoff_month` has the same value for every customer: it cannot change their order, only the level of the probabilities (or interactions). In training, it mostly serves to recognise the cutoff (10 distinct months) and to learn the churn rate of a season observed only once. That is useful if the season repeats, risky otherwise: it is judged on validation.

## D-016 — Baselines: an RFM rule without learning and a logistic regression

- **Decision.** Two references that LightGBM has to beat:
  - **RFM rule.** For each customer, their rank (percentile) among the training rows in recency (the older, the riskier), in frequency (`n_purchase_days_180d`) and in monetary value (`sales_180d`; the lower, the riskier). The risk is the mean of the three ranks. The rule never uses the label; only the training distributions serve as a reference.
  - **Logistic regression.** Counts and amounts (and the overdue ratio) go through `log1p`, empty values are replaced by the median, then everything is standardised. Each step is fitted on `split = 'train'` only (scikit-learn pipeline). The regularisation strength `C` is chosen among {0.01, 0.1, 1, 10} on the validation PR-AUC.
- **Alternatives.** RFM quintiles 1-5 (many ties, which distorts the top 10%); recency alone; no logistic regression.
- **Why.** The RFM rule is what an account manager would do without data science: if the model does not beat it, it is useless. The logistic regression shows what a simple, readable model gains. Continuous ranks avoid the ties of quintiles. `log1p` brings the highly skewed amounts (from £1 to £180,000) to a scale that a linear model can use.

## D-017 — LightGBM: settings, calibration and threshold on validation, test read only once

- **Decision.**
  - **Grid.** 6 settings (`num_leaves` ∈ {7, 15, 31} x `min_child_samples` ∈ {20, 100}), with a learning rate of 0.03 and subsampling of 80% of the rows and columns. Each model is trained on train and stops when the validation log loss (2011-06-01) has not decreased for 100 trees. The setting with the best validation PR-AUC is kept.
  - **Final model.** It is the best validation candidate (logistic regression or LightGBM, with or without `cutoff_month`).
  - **Calibration.** A Platt calibration (a 2-parameter logistic regression on the model's raw score) is fitted on validation.
  - **Threshold.** The decision threshold maximises F1 on validation (calibrated probabilities), then it is frozen. The business threshold will come in step 6, from the cost assumptions.
  - **Test.** The test (2011-09-01) is read only at the end, once everything is frozen. The code guarantees it: the selection function receives neither the test nor its label.
  - **No retraining.** The model is not retrained on train + validation.
- **Alternatives.** Isotonic calibration (a step curve, too flexible for 1,957 rows); no calibration; a final retraining on train + validation (allowed by the method); a wider hyperparameter search (Optuna).
- **Why.** Early stopping and the grid, tuned on a future cutoff never seen in training, mimic real use. Platt only shifts the level and slope of the probabilities: it cannot overfit 1,957 rows. Retraining would give a different model from the one the calibration and the threshold saw, and nothing would make it possible to check this new pair without touching the test. It would only add one more cutoff (8% of the rows). A large hyperparameter search on a single validation cutoff would overfit that cutoff. Accepted limitation: validation is used for early stopping, selection and calibration at once, so its scores are optimistic; only the test gives an honest figure.
- **Result on validation (written before reading the test).** The 20 candidates are within 0.01 of PR-AUC of each other:
  - best LightGBM with `cutoff_month` (`num_leaves` = 15, `min_child_samples` = 100, 308 trees): 0.703;
  - best LightGBM without the month: 0.701;
  - best logistic regression: 0.699 (`C` = 0.01, without the month);
  - RFM rule: 0.672.

  Following the rule set in advance, the final model is the LightGBM with `cutoff_month` (validation log loss 0.551 against 0.556 without the month). Platt calibration: a = 1.08, b = 0.15 (almost the identity). F1 threshold: 0.37. The gap with the logistic regression is of the order of noise on 1,957 rows, and it is flattered because early stopping saw the validation set: the test will tell whether LightGBM adds anything.
- **Result on the test, and what is not done with it.**
  - LightGBM with the month scores 0.554 PR-AUC, the logistic regression 0.545 (gap +0.009, 95% bootstrap interval [−0.009, +0.025]) and the RFM rule 0.506 (gap +0.048 [+0.015, +0.079]). LightGBM is not demonstrably better than the logistic regression; both beat the RFM rule.
  - LightGBM without the month scores 0.559, a gap of the order of noise. The model is not changed for all that: choosing based on the test would mean tuning on the test. The month mostly improves calibration (Brier score 0.181 against 0.196; predicted churn 32.9% for 31.9% observed).
  - The leakage reviews noted that `churn.train` ran three times: twice before the first report, then once to regenerate it after its text was corrected. The models, the choices and the figures were identical (fixed seeds), and nothing was tuned between the runs.

## D-018 — Evaluation on the test and run tracking with MLflow

- **Decision.**
  - **Test metrics.** PR-AUC (main metric), ROC-AUC, precision and lift on the riskiest 10% of customers, Brier score and a calibration table (predicted rate against observed rate by decile). The frozen threshold also gives precision, recall and the share of customers flagged.
  - **Segments.** All these metrics are also computed for one-time buyers and for regular customers.
  - **Tracking.** Each run is recorded in MLflow locally: parameters, validation metrics, then a final run with the test metrics, the report and the figures. The store (`mlflow.db`, `mlruns/`) stays out of the repository.
  - **Outputs.** `uv run python -m churn.train` regenerates `docs/model_report.md` and saves the model in `data/models/`.
- **Alternatives.** Accuracy or ROC-AUC alone; tracking runs in a spreadsheet; an MLflow server.
- **Why.** With 32% churn on the test, PR-AUC directly measures the quality of the list of customers to contact, where ROC-AUC stays flattering. Precision on the top 10% corresponds to a fixed-size campaign. Calibration matters because step 6 will multiply probabilities by amounts. The segments show whether the model knows anything about new customers, whose history is thin. MLflow keeps a trace of each run, which avoids picking the "best" result from memory.

## D-019 — SHAP explanations: global and per customer, seasonal effect set apart

- **Decision.**
  - **Method.** The final model is explained with SHAP (`TreeExplainer`, exact for trees), on the raw score scale (log-odds), before calibration. A customer's contributions add up exactly on that scale: base value + sum of the contributions = the customer's score. Platt calibration only multiplies this score by a = 1.08 and then adds b, so the order and direction of the contributions stay the same.
  - **Global view.** On the test cutoff: importance (mean |contribution|) and a beeswarm plot showing in which direction each feature pushes the risk. SHAP uses only the features, never the label: explaining the model on the test tunes nothing.
  - **Per-customer view.** The 3 factors that raise the risk the most and the 3 that lower it the most, with the value of the feature.
  - **Seasonal effect.** The contribution of `cutoff_month` is taken out of this list and shown as a "seasonal effect", shared by the whole cutoff.
- **Alternatives.** LightGBM's native importance (number of splits or gain, with no direction and no per-customer reading); permutation importance (global only); LIME (a local approximation, unstable from one run to the next); explaining the calibrated probabilities (the contributions no longer add up).
- **Why.** SHAP gives the same global and individual reading, with a direction (the factor pushes towards leaving or towards loyalty), which step 7 needs to suggest an action. Within a cutoff, `cutoff_month` has the same value for every customer: it is the most "important" feature on the test (mean |SHAP| 0.59), but it only says that customers active at the end of August almost all come back to buy during the pre-Christmas peak (September to November, the strongest quarter of the year), hence the lowest churn of all cutoffs. It is not a sales lever, so it is not presented as a reason specific to the customer.

## D-020 — Gain curve: quantified assumptions (business decision) and targeting rule

- **Decision.**
  - **Simulation.** It runs on the test cutoff (2011-09-01), with the frozen final model. For each customer contacted:
    - if they would really have left, the action keeps them with probability **s** and protects their **value**;
    - whether they leave or not, the call costs **c**.
  - **Calculation.** Protected revenue = s x value, summed over the contacted customers who churned. Net gain = margin **m** x protected revenue − c x number of customers contacted.
  - **Value of a kept customer.** Their revenue over the 90 days before the cutoff, taken as an estimate of the next quarter. It is known at the cutoff. Corrected by D-021: it is now the revenue net of all cancellations, "Manual" lines included.
  - **Chosen assumptions** (central scenario, call only, no discount): s = 20%, c = £20, m = 30%. Sensitivity: a prudent scenario (10%, £30, 25%) and an optimistic one (30%, £10, 40%).
  - **Targeting rule.** A customer is contacted if their expected gain is positive: p x s x m x value > c, with p the calibrated probability. Customers are ranked by this expected gain. The curve by probability alone and random targeting are plotted for comparison.
- **Alternatives.** A 5% discount on the next order, also granted to customers who would have stayed (option B, rejected). The value as the actual revenue of the next quarter (unknown at decision time, and zero for churners). Fixed-size targeting (top 10%). A threshold chosen at the maximum of the test curve.
- **Why.** A sales call is the easiest action to defend in B2B, and its cost is clear. The expected gain rule follows from the assumptions: it is not tuned on the test, unlike a threshold chosen at the peak of the observed curve. It uses the calibrated probability, hence the value of calibration (D-017). Ranking by expected gain rather than by probability alone puts the large at-risk customers first, which the curve makes it possible to check.
- **Accepted limitations.** The success rate is an assumption, not a measurement: only a campaign with a control group would measure it. The previous quarter's value overestimates that of customers who were already slowing down. The gain is simulated on a single cutoff, September, where churn is the lowest of the year (the following quarter is the pre-Christmas peak), while the value comes from a slack quarter (June to August): another season would give different figures.

## D-021 — Value of a kept customer: net revenue over 90 days, "Manual" cancellations included (business decision, issue found on the test)

- **Decision.**
  - **New definition.** The value of a kept customer in the gain curve (D-020) becomes their **net revenue over the 90 days before the cutoff**: product sales, minus product cancellations, minus "Manual" cancellation lines (code `M` on a `C` invoice), all dated within the same window. A negative value is set to 0.
  - **Where it is computed.** In dbt:
    - `stg_manual_cancellations` isolates the "Manual" lines, with the same exact-copy rule as `stg_transactions`;
    - `customer_value` computes the value per (customer, cutoff);
    - `churn_dataset` carries it in the `net_sales_90d` column.
  - **It is not a feature.** The column is not on the allowlist and is listed in `NOT_FEATURES`. The model, its features and the figures of step 5 do not change.
- **How it was found.** Through the leakage review of step 6, while looking at **the test**.
  - Customer 15098 orders 60 baskets at £649.50 (£38,970) on 2011-06-10, then a "Manual" line cancels that amount three minutes later.
  - The cleaning (D-012) removes `M` lines as non-products, and `sales_90d` is counted before cancellations. So the order stayed and the cancellation disappeared. The customer's value was £39,916.50 for actual revenue of £649.50, and they accounted for £2,375 of the £3,304 gain in the central scenario.
  - Scale: 397 "Manual" cancellation lines (229 customers, £337k), including 27 customers in the test.
  - It is not leakage: everything happens before the cutoff. The fix is a general rule, applied the same way to every cutoff, and not a special treatment of this customer; no cap was set based on the test. The gain figures published afterwards are therefore a second look at the test.
- **Alternatives.**
  - Fixing the cleaning itself ("Manual" cancellation lines become cancellations in the features), with net feature amounts. That would require retraining, redoing the review and looking at the test a third time. Over the 180-day feature window, 340 training rows out of 21,841 (94 customers, 1.6%) contain a "Manual" cancellation; to be reconsidered later. Done since: that is D-027.
  - Changing nothing and documenting it.
  - Also deducting discounts (code `D`, £13.8k over 52 customers) and the other adjustments: outside the chosen scope, and small.
- **Why.** A customer's value must be what they actually paid: an order cancelled the same day protects no revenue. Fixing only the value corrects the wrong figure in the gain curve without touching the model, which had already been reviewed and evaluated.
- **Accepted limitation.** "Manual" sales lines (code `M` on a normal invoice: 688 lines after deduplication, 443 customers) are not added to the value, whereas "Manual" cancellations are subtracted from it. The value is therefore slightly conservative when a customer has both in the window: in the test, 4 customers, £646 at most.

## D-022 — LLM layer: the code decides whom to contact, the LLM picks the allowed action and writes the brief

- **Decision.**
  - **Whom to contact, and through which channel.** The code decides, with the expected gain rule (D-020, central scenario):
    - a call is allowed only if its expected gain is positive;
    - otherwise, an email is allowed if the calibrated probability reaches the threshold frozen in D-017 (0.37);
    - otherwise, no action, and the LLM is not called.
  - **Closed catalogue, with no discount at all** (consistent with the call-only choice of D-020):
    - `reactivation_call`: a call to a regular customer;
    - `second_order_call`: a welcome call to a customer with a single purchase day;
    - `service_recovery_call`: a quality call, allowed only if the customer has cancellations;
    - `reorder_reminder_email`;
    - `no_action`.
  - **Role of the LLM.** It receives a fact sheet: probability, 90-day net value (D-021), expected gain of a call, new or regular customer, country, the 3 SHAP factors that raise the risk and the 3 that lower it (D-019, seasonal effect set apart). It picks the action among those allowed and writes, in English, a headline, 1 to 3 reasons that each cite a factor from the fact sheet, and 2 or 3 talking points.
  - **Reference rule.** A simple rule serves as a point of comparison and as fallback text: a quality call if a cancellation is among the risk factors, otherwise the segment's call.
- **Alternatives.** Letting the LLM decide whom to call (it would spend the budget without any costing); a volume discount (option B of D-020, rejected); fully fixed texts, with no LLM.
- **Why.** The decision that costs money stays computed, tested and defensible with the assumptions chosen in D-020. The LLM only steps in where it adds something: linking a customer's factors to a reason and to a concrete conversation for the account manager. The choice of action is real only for customers with two allowed calls (about a third of the calls in the test); for the others, the LLM's value lies in the text, and the reference rule makes it possible to say so honestly.
- **Status.** Catalogue approved on 2026-11-25 before the merge (business decision).

## D-023 — Provider: Claude through Claude Code and a personal subscription, answers versioned in a cache

- **Decision.**
  - **How the model is called.** Claude Opus 5.5 (`claude-opus-5-5`, effort `low`) is called with Claude Code's `claude -p --json-schema` command, in print mode, with a personal subscription and no API key. There are no tools, no MCP server, no saved session and no user settings (`--setting-sources=project,local`), and the call starts from an empty temporary folder.
  - **What the model receives.** The system prompt, the customer's fact sheet, and what Claude Code adds by itself: the account's email address (no answer repeats it; this is checked).
  - **Fix after the leakage review.** The first answers had also received the personal file `~/.claude/CLAUDE.md`, a three-line note about another tool, unrelated to the task. It has been excluded since, and every answer was requested again.
  - **The cache.** Each answer is saved in `llm_cache/retention.jsonl`, versioned in the repository. The key is the SHA-256 hash of the model, the effort, this context, the system prompt, the fact sheet and the schema: any change to one of them means the answer is requested again. Answers that are no longer used are moved to `llm_cache/stale.jsonl`, not deleted.
  - **Replaying offline.** CI, the online app and anyone who clones the repository replay the cache with no connection and no key. A customer missing from the cache gets the fallback text, flagged as such.
  - **Changing provider** comes down to writing a class with a `complete` method.
- **Alternatives** (with their costs): Gemini Flash-Lite on the free tier; Claude Haiku 5.5 through the API, about $0.30 for the step; an open model run locally with Ollama.
- **Why.**
  - **The choice.** I have a Claude Max subscription, and I want to use its tokens rather than pay for an API on top.
  - **What the terms allow.** The Claude Code documentation reserves subscription login for ordinary use of Claude Code. It explicitly allows a user to log in to the unmodified Claude Code binary with their own subscription. It does, however, forbid routing other users' requests through a subscription. Here, I run the official binary on my machine, for my project, for about 200 answers. The public app never makes a call: it reads the cache.
  - **The model.** Opus 5.5 was chosen before any measurement: it is the most capable model offered by default, and the subscription covers its cost. At low effort, it answers in 5 to 6 seconds. The check with Haiku 5.5 in the report is not used to revisit this choice: comparing models on the test would mean choosing based on the test (D-017).
  - **The cache.** It makes the demo reproducible and free, and it protects against model changes.
- **Accepted limitations.**
  - Claude Code's print mode is designed for a developer, not for a service: in production, the calls would go through the API, with a key and the official SDK.
  - The documentation announces that `--bare` (which requires an API key) will become the default mode of `-p`: the command will then have to be adapted.
  - The LLM's answers are not deterministic: only the cache guarantees that the same ones are read back.

## D-024 — Guardrails checked in code and a small evaluation on fixed samples

- **Decision.**
  - **Guardrails, applied to every answer, on top of the JSON schema sent to the model** (whose closed lists already restrict the action and the factors):
    - exact fields and types;
    - allowed action;
    - known and distinct factors, including at least one factor that raises the risk;
    - for each reason, a direction (`raises risk` or `lowers risk`) identical to the one on the fact sheet: a factor that lowers the risk can say why the customer is worth the effort, never why they might leave;
    - no factor without a value (average gap and overdue ratio of a customer with a single purchase day): it would only repeat that status;
    - maximum lengths;
    - no discount or commercial concession (a list of patterns: discount, voucher, free shipping, % off…);
    - no number missing from the fact sheet, thousands separators ignored; the cutoff date is not a source of numbers (2011-09-01 justifies neither a 9 nor a 1).

    A rejected answer is requested again once, with the list of problems. If it is still rejected, it is replaced by a deterministic text built from the facts; a test checks that this text itself passes every guardrail.
  - **Evaluation** (`uv run python -m churn.llm_eval`, report `docs/llm_evaluation.md`), on samples drawn with a fixed seed:
    - **development**: 16 customers from the validation cutoff, the only ones looked at while writing the prompt. Three versions of the prompt: v1 passed every check, but the direction of each factor was only checked by hand; v2 adds the `effect` field, checked in code; v3 forbids citing a factor without a value, after four answers out of 16 did so;
    - **evaluation**: 50 customers from the test cutoff, the same number per kind of brief (new-customer call, regular-customer call, call with cancellations, email). Calls are therefore deliberately oversampled: 87% of the test customers who go through the LLM get an email. They are answered with the frozen prompt;
    - **control**: the same 50 test customers, passed to a smaller model (Haiku 5.5). It was added after reading the first run, because no guardrail had fired. It is used to see whether the guardrails react to real answers, and it chooses nothing, not even the model;
    - **demo**: the 150 customers of the scoring cutoff with the highest expected gain of a call (100 calls, 50 emails).
  - **Measures**: answers accepted on the first try, after the retry, or replaced; rules broken on the first try, with a 95% upper bound when none is seen; agreement with the reference rule when two calls are allowed; tokens and duration. The quality of the texts goes through a human review grid of 10 answers, still to be filled in.
  - **Protocol enforced by the code** (after the leakage review):
    - `--live` only asks the LLM for the development sample;
    - `--final` is required for the test, control and demo samples;
    - each final run is logged in `llm_cache/eval_runs.json` (date, commit, prompt, context, results);
    - a prompt different from the one of the first run on the test is refused without `--second-look`.
- **Alternatives.** An LLM judge (a second model that grades the first: cost, and a bias that is hard to measure); evaluating directly on the test (the prompt would be tuned on the published figures); no guardrails (trusting the model).
- **Why.** The serious errors of a sales text can be checked in code: an unplanned discount, an invented figure, an action outside the budget. They are therefore blocked before an account manager reads them. Developing on validation and measuring on the test follows the discipline of step 5, even though no label is used: the evaluation does not measure churn, only compliance with the rules.
- **Result** (selected run, see `llm_cache/eval_runs.json`):
  - **Test.** 48 of the 50 first answers pass every rule. The other 2 had a headline of more than 25 words, and the retry fixed both. The rate of first answers needing a retry is therefore 4%, with an exact 95% interval of 0.5% to 13.7%.
  - **Control** (Haiku 5.5): 1 out of 50, same rule. **Demo**: 1 out of 150, same rule.
  - **No other rule broken**: no discount, no invented figure, no wrong factor or direction. No customer ends up with the fallback text.
  - **The choice between two calls** matches the reference rule 11 times out of 12 on the test; the only difference is listed in the report.
  - **The rules that are never broken** are easy to follow when the schema closes off the action and the factors. The tests show that they are detected, using fabricated answers.
- **Leakage review (2026-11-25).** It found no leakage: no label and no post-cutoff data in the fact sheet (identical prompts once the label is removed), no tuning on the test, steps 5 and 6 unchanged. It raised two protocol issues and four remarks, all fixed:
  - **Haiku control.** It was added after reading the test, and D-023 drew a conclusion from it about the choice of model. That conclusion is removed, and the control chooses nothing.
  - **Separation between development and test.** It only relied on habit: a `--live` run queried every sample. It is now enforced by the code.
  - **Deleted answers.** The v1 and v2 answers of the development sample had been deleted by the cache cleanup. They cannot be recovered; the account of the three versions above rests on my working notes. Since then, nothing is deleted any more.
  - **Number check.** It accepted the digits of the cutoff date; it no longer does.
  - **Uncertainty.** The counts are given with an interval.
  - **Label.** It is removed by the code before the fact sheets are built.
  - **Model context.** Print mode loaded a personal instructions file (D-023). It is excluded, and every answer was requested again with the same prompt v3. **The test was therefore answered twice with the same prompt.** Both runs are logged, and the answers from the first are in `llm_cache/stale.jsonl`. The first run had no answer needing a retry, the second had 2: that is the variability from one run to the next.
- **Accepted limitations.**
  - Only numbers written as digits are checked.
  - The check verifies that a number appears in the fact sheet, not that it is attached to the right fact (a "30" can come from "last 30 days").
  - A made-up fact with no number is only caught by the human review.
  - The cache only covers these samples.
  - The real effect of an action on retention is not measured: that would take a control group.

## D-025 — Serving: batch scores served by a FastAPI API and a Streamlit app, slim Docker image

- **Decision.**
  - **Batch scoring.** `uv run python -m churn.score` applies the frozen model to the scoring cutoff (2011-12-10: 2,885 active customers, no label). It writes `app_data/scores.parquet` (218 KB, versioned), which contains for each customer:
    - the probability, the net value and the expected gain of a call;
    - the allowed actions;
    - the SHAP factors, with their contribution for the chart;
    - the retention brief: the LLM answer taken from the cache for the 150 priority customers, a template text for the others, the rule for the 507 low-risk customers.

    This module never calls the LLM.
  - **FastAPI API** (`churn.api`):
    - `/health` and `/summary`;
    - `/customers`: priority order, filter by action, pagination;
    - `/customers/{id}`: 404 if the customer is not active.

    Pydantic schemas document the responses on `/docs`.
  - **Streamlit app** (`app/streamlit_app.py`): key figures, a warning about the December effect, a filterable priority list, a customer page with a SHAP chart, reasons, talking points and the source of the text (LLM, template or rule).
  - **Dependencies.**
    - An `app` group (fastapi, uvicorn, streamlit, pyarrow). `uv sync` always installs everything, because the default groups are `dev` and `app`.
    - `app/requirements.txt` is exported from `uv.lock`, with the exact versions and the hashes. CI checks that it matches the lock.
  - **Docker image.**
    - Base `python:3.12.16-slim-trixie`, pinned by digest.
    - Installation of the `app` group only, with `pip --require-hashes`.
    - Copy of the four serving modules, the scores file and the app. `.dockerignore` as an allowlist.
    - Non-root user.
    - Starts the app by default (port 8501), or the API with `uvicorn churn.api:app` (port 8000).
    - Size measured in CI: 188 MB compressed, 816 MB on disk.
  - **CI.**
    - New `docker` job: it builds the image, starts the API and the app, waits until they respond, then queries the API (list, customer, 404).
    - The test job also runs the app with `streamlit.testing` and checks that the serving code does not import the training stack.
- **Alternatives.**
  - Live scoring in the API: LightGBM and SHAP would be needed in the image, along with features that are only computed in the warehouse.
  - An app that calls the API: two services to host for the demo.
  - An image with every dependency: dbt and MLflow are of no use for serving.
  - JSON instead of Parquet: 4.6 MB against 218 KB, because the template texts repeat.
- **Why.**
  - Churn is decided once a quarter. Scores computed in batch and served as they are make the simplest design to verify, and the same table feeds the API, the app and the image.
  - Separating the dependencies keeps the image small and proves, with a test, that serving does not depend on training.
  - Copying the serving files explicitly makes CI fail when an import is missing, instead of finding out online.
- **Fix (2026-11-28).** `load_scores` kept the first file it read in memory. After option B was merged, Streamlit did pick up the new `scores.parquet`, but the online app kept serving the old one until a manual restart. The cache now depends on the file's modification time and size: a new version is read again without a restart. A test checks this, and it fails with the old code.
- **Accepted limitations.**
  - The scores are frozen at 2011-12-10. A new quarter requires rerunning ingest, transform and score, then the LLM for the new priority customers.
  - The December effect (58% mean probability, 935 profitable calls) comes from the single December seen in training. The app displays it.
- **Hosting.** See D-026.

## D-026 — Online demo: Streamlit Community Cloud, deployed when the repository goes public

- **Decision.**
  - **Where and how.** The app is hosted on Streamlit Community Cloud, from the `main` branch, once the repository is public. Entry file `app/streamlit_app.py`, Python 3.12, planned address `churn-retention-mbolmier.streamlit.app`.
  - **Dependencies.** Community Cloud takes the dependency file in the app's folder first, so `app/requirements.txt`, before `uv.lock`. These are the exact versions of the Docker image, with their hashes, without the training stack.
  - **Code.** The app imports `churn.serving` directly from `src/`, without installing the package.
  - **No key and no LLM.** The app reads `app_data/scores.parquet`; there is no key and no LLM call.
  - **Check.** In a fresh Python 3.12 environment, with only `app/requirements.txt` installed with hash checking and the `churn` package not installed, the app renders fully (`streamlit.testing`).
- **Visibility: no private phase (decision of 2026-11-25).**
  - **What a private repository requires.** To read a private repository, Streamlit asks GitHub for the `repo` permission: read and write access to every public and private repository of the account (code, issues, PRs, settings, webhooks, deploy keys), plus the management of its organisations' resources. This was observed on GitHub's authorisation screen, at the first deployment attempt.
  - **The chosen option.** This permission was refused, as too broad for a demo, and the authorisation was revoked. The app will be deployed when the repository goes public (step 9), with only the access to public repositories that Streamlit already has. It will therefore become public at the same time as the repository.
  - **What will be public.** The scores, the SHAP factors and the retention briefs for the 2011-12-10 cutoff. These are data derived from the public UCI data (CC BY 4.0), with the dataset's anonymous customer IDs, and no personal data at all.
- **Deployment (2026-11-28).**
  - **Going live.** The repository went public. The app runs at https://churn-retention-mbolmier.streamlit.app, from `main`.
  - **Dependencies used.** The log confirms an installation by uv from `app/requirements.txt` (40 packages, neither LightGBM nor MLflow), on Python 3.12.16. It also notes the presence of `uv.lock` and `pyproject.toml`, which were not used.
  - **Python version.** The form offered Python 3.14 by default, not 3.12 as the documentation said: the version was chosen by hand.
  - **The only difference from the lock.** Community Cloud automatically replaces `pyarrow` 26.0.1 with 24.0.0, because of a known crash (apache/arrow#50471). Checked online: the scores file is read correctly and the app shows the same figures as locally.
  - **Access.** An anonymous visitor lands on the app, with no login screen.
  - **Updates.** A push to `main` updates the online app's files without restarting its process. The data is read again thanks to the D-025 fix. However, Streamlit only watches the app's folder: a change to `src/` may require a restart, from "Manage app" then "Reboot app".
- **Alternatives.**
  - Hugging Face Spaces with the project's Docker image: paid since 2026, because Docker Spaces require the PRO subscription.
  - Another Docker host (Render, for example): not evaluated.
- **Why.**
  - It is free and linked to the GitHub repository: every push to `main` redeploys the app.
  - Community Cloud reads the project's locked dependencies.
  - The trade-off: it is not the Docker image that runs online, but the same exact versions. The image is still built and tested in CI.
- **Accepted limitations.**
  - The app goes to sleep after 12 hours without a visit; one click is enough to wake it up.
  - It is hosted in the United States.
  - The documentation does not say whether the branch of a deployed app can be changed: hence the deployment from `main` rather than from a step branch.

## D-027 — Option B: "Manual" cancellations become cancellations in the features, test read a third time

- **Decision.**
  - **What changes.** The "Manual" cancellation lines (code `M` on a `C` invoice, isolated by `stg_manual_cancellations`, D-021) enter `customer_features` like product cancellations: at their own date, without being linked to the original invoice. They count in the cancelled amount (`cancelled_amount_180d`), and therefore in the cancellation rate (`cancellation_rate_180d`). They also count in the number of cancelled invoices (`n_cancelled_invoices_180d`): that is the option chosen. An invoice that mixes product cancellations and a "Manual" line counts only once.
  - **What does not change.**
    - Sales stay gross (`sales_90d`, `sales_180d`, average basket), as for product cancellations. Recency, tenure, purchase days, invoices, distinct products and country only read product lines.
    - The label and the population still ignore cancellations: a purchase remains a purchase, even if it is cancelled the same day.
    - The gain value (`net_sales_90d`, D-021) already deducted these lines. "Manual" sales lines (code `M` on a normal invoice) stay excluded, as in D-021.
    - Also unchanged: the feature list (D-015), the grid, the selection rule, the calibration method and the threshold rule (D-017), the gain assumptions (D-020) and prompt v3 (D-024). The calibration and threshold values, on the other hand, are refitted on validation.
  - **Scale.**
    - 397 "Manual" cancellation lines, on 360 invoices (229 customers, £337k); 310 of these invoices have no other line.
    - Over the 180-day window, the fix changes 340 training rows out of 21,841 (94 customers, 1.6%), 104 of them with no other cancellation. It also changes 34 validation rows out of 1,957, 43 test rows out of 1,919 and 59 scoring rows out of 2,885.
    - In the test, the cancelled amount of customer 15098 goes from £297 to £39,267, and their cancellation rate from 1% to 98%.
- **Retraining and third read of the test** (written before running `churn.train`).
  - `churn.train` redoes the whole D-017 procedure on the new features. The final model is whatever the rule set in advance gives, the best validation PR-AUC. It is not changed based on the test.
  - The test (2011-09-01) has already been read twice: to evaluate the model (D-017), then for the corrected gain figures (D-021). This retraining is its **third read**. The previous test figures stay in this log, for comparison.
  - **Validation first.** `churn.train` reads validation and test in the same run. The selection is therefore first run on its own (`select_model`, which does not receive the test), and its results are written below and committed. Only then does `churn.train` redo the same selection (fixed seeds) and read the test.
  - **Option B stays, whatever the test says.** The issue was found through a test row: customer 15098 churned there, since only a churned customer brings in a gain (D-021). The fix changes precisely that row. Comparing the test PR-AUC with that of D-017 to keep or cancel option B would amount to choosing on the test. The before/after comparison is judged on validation (PR-AUC of 0.703 in D-017); the difference on the test is only described.
  - The fix remains a general rule, applied the same way to every cutoff. It has no parameter, so nothing in it is tuned on the test.
- **LLM briefs.**
  - The probabilities and the SHAP factors change with the model, so the fact sheets do too: almost no answer in the cache matches any more.
  - Every answer is requested again from the LLM (`churn.llm_eval --live --final`), with the same model, the same context and the same prompt v3.
  - This is the **third run of the test sample**. It is logged in `llm_cache/eval_runs.json` with a note, and the old answers go to `stale.jsonl`. The prompt is not modified based on this run.
- **Alternatives.**
  - Counting "Manual" lines in the amounts only (rejected). 104 training rows would then have a cancelled amount with "0 cancelled invoices". And the quality call (D-022), allowed only when that number is positive, would remain closed to them.
  - Sales net of cancellations. Every row with a product cancellation would change, not just these 340. And a cancellation would sometimes be deducted from the sales of another window, when the original order is older.
  - Keeping "Manual" lines in `stg_transactions`. They would change the cleaning counts and the "products only" rule (D-012), whereas the dedicated model already exists.
  - Changing nothing: that was the status quo of D-021.
  - Keeping the template texts instead of requesting the answers again (rejected): the demo would no longer show any text from the LLM.
- **Why.**
  - A "Manual" cancellation is a credit note like any other: the order stayed in the sales, but the customer did not pay for it. For a product cancellation, the model sees the sale and the cancellation; for a "Manual" cancellation, it only saw the sale.
  - Treating both the same way makes the features consistent with the gain value (D-021) and with the "cancellations at their own date" rule.
  - Counting the invoice keeps the brief readable for the account manager, since a cancelled amount goes with at least one cancelled invoice. It also opens the quality call to these customers.
- **Why it is not leakage.** The "Manual" lines join the product lines before the single join, which filters `invoice_day < cutoff_date`. Their deduplication compares exact copies, row by row.
- **Checks.**
  - **Synthetic dataset.** It gains four cases:
    - a £600 order cancelled one hour later by a "Manual" line on its own invoice, as for customer 15098;
    - a "Manual" line on the same invoice as a product cancellation, dated at midnight on a cutoff day;
    - a "Manual" line in the label window of the test cutoff;
    - a "Manual" sales line, which must stay excluded.

    The "time travel" test also runs at the test cutoff.
  - **Two new dbt tests**, which also run on the real data:
    - the features see every cancellation that the value deducts (on the old features, this test flags 205 customer-cutoff rows);
    - the three cancellation features are equal to an independent recount, explicitly bounded to `[cutoff − 180 days, cutoff)`. This test bounds the features from above: a leak can only inflate them.
  - **Deliberate leaks.**
    - "Manual" lines that escape the date filter: the recount fails on 755 real rows (tried on a copy of the warehouse). On the synthetic dataset, the "time travel" test fails at all three cutoffs, even without the recount.
    - "Manual" lines from the cutoff day: the recount fails, and so does the "time travel" test.
    - "Manual" lines removed from the number of invoices (the rejected option): the first new test fails.
  - **Real data.**
    - `dbt build` passes its 39 tests.
    - Between the old and the new table, only the three cancellation features change: on 340 training rows, 34 validation rows, 43 test rows and 59 scoring rows.
    - Sales move by at most £7e-11, because DuckDB sums in parallel, in an order that varies from one build to the next.
    - The cancellation rate exceeds 1 on 47 rows instead of 16: a "Manual" credit note can relate to an order older than the window. It goes up to 14.3 for customer 17017.
- **Leakage review (2026-11-28).**
  - **Verdict.** It finds no leakage. It recomputed the three features from the raw table, and all 28,602 rows match. It checked that the "Manual" credit notes carry their real date, since invoice numbers increase over time, and that their deduplication holds. It computed no statistic on the test label.
  - **Its remarks, all addressed before retraining:**
    - `churn.train` reads validation and test in a single run: the selection is therefore run on its own first (see above);
    - the issue was found through a test row: hence the sentence "option B stays, whatever the test says";
    - an upper bound on the real data was missing: that is the recount test;
    - it had to be proven that the "time travel" test catches a leak of "Manual" lines: this is done, and a "Manual" line in the label window of the test cutoff makes it useful at that cutoff too;
    - for the LLM, the final run gets a note (`--note`), and `churn.score` runs after it.
- **Result on validation** (written and committed before reading the test; selection run on its own, without the test).
  - **The candidates.** All 20 are still within 0.01 of PR-AUC, from 0.692 to 0.701.
  - **The final model**, following the rule set in advance, is the LightGBM with `cutoff_month`, `num_leaves` = 31, `min_child_samples` = 20 (249 trees): validation PR-AUC 0.701, log loss 0.552. Before option B, it was `num_leaves` = 15, `min_child_samples` = 100 (308 trees), with 0.703 and 0.551.
  - **The baselines.**
    - Best LightGBM without the month: 0.699 (before: 0.701).
    - Best logistic regression: 0.695 (`C` = 0.01, without the month; before: 0.699).
    - RFM rule: 0.672, unchanged, since it does not read cancellations.
  - **Calibration and threshold.** Platt: a = 1.068, b = 0.148 (before: 1.081 and 0.151). F1 threshold: 0.351 (before: 0.370). This frozen threshold is now the one that opens the reminder email (D-022).
  - **Reading.** On validation, option B gains nothing: the final model loses 0.002 of PR-AUC, of the order of noise on 1,957 rows. It stays for the reason given above: correct features, consistent with the gain value. The selected setting changes, but the candidates are so close that their order is down to noise.
- **Result on the test, and what is not done with it** (third read, after the validation commit).
  - **`churn.train` redoes the same selection** as the validation-only run: same model, same 249 trees, same calibration and same threshold.
  - **The figures.**
    - The final model scores 0.561 PR-AUC (0.554 in D-017), the logistic regression 0.543 (0.545) and the RFM rule 0.506 (unchanged).
    - The final model has a ROC-AUC of 0.756, a precision of 63.0% on the riskiest 10% and a Brier score of 0.180. It predicts 33.0% churn for 31.9% observed.
  - **The gaps.** With the logistic regression, the gap is +0.018, with a 95% bootstrap interval of [−0.001, +0.035]: it is still not demonstrable. With the RFM rule, it is +0.055 [+0.021, +0.087].
  - **What is not done with it.**
    - The test gains 0.007 while validation loses 0.002: these are two differences of the order of noise, and neither decides option B.
    - LightGBM without the month scores 0.559: the model is not changed.
  - **Customer 15098.** This customer becomes the "one-time buyer, highest risk" example in `docs/explanations.md`, chosen by the code (92.8%, driven by their 98% cancellation rate). That is the expected effect of the fix on the very row that led to it. It proves nothing more.
  - **The gain (central scenario).** 113 customers called (5.9%), for a net gain of £1,031 per quarter (117 and £920 before), or £759 without the top customer. Prudent: −£108 (−£78 before); optimistic: £15,341 (£15,105 before). Ranking by probability alone brings in £19 at best, with a single call, and loses money from the third call on.
- **LLM briefs: result of the third run** (logged in `llm_cache/eval_runs.json`).
  - **Answers.** 267 answers are requested again from the LLM. Only one fact sheet stayed identical to the character: that of customer 14482, in the development sample (probability rounded to the nearest percent, same factors). Its answer is taken from the cache, as the key requires. The other 269 old answers are in `stale.jsonl`.
  - **Test.** 48 of the 50 first answers pass every rule. The other 2 (customers 14257 and 15582) had a headline of more than 25 words, and the retry fixed them. The rate of first answers needing a retry stays at 4%, with an exact 95% interval of 0.5% to 13.7%. The choice between two calls matches the reference rule 12 times out of 12 (11 out of 12 in the previous run).
  - **Control and demo.** The control (Haiku 5.5) has no answer needing a retry out of 50, and the demo none out of 150. No customer ends up with the fallback text.
  - **What this run does not settle.** The prompt remains v3, and no answer was chosen between two runs.
- **Demo scores** (cutoff 2011-12-10, 2,885 active customers).
  - 932 profitable calls (935 before), including 66 quality calls (57 before); 1,479 emails (1,443); 474 customers with no action (507).
  - The mean probability stays at 58%: that is the December effect (D-025).
  - The 150 priority customers have a brief written by the LLM.
  - The app screenshots in the README were retaken.
  - **Serving fix.** `churn.score` rounded the expected gain of a call to the penny. That of customer 17966 (£0.0035, call allowed) therefore became £0.00, and an app test flagged it. The gain is now stored unrounded, and the app still displays it to the penny. A unit test covers this case.
