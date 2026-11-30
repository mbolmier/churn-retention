# churn-retention

[![CI](https://github.com/mbolmier/churn-retention/actions/workflows/ci.yml/badge.svg)](https://github.com/mbolmier/churn-retention/actions/workflows/ci.yml)

Predict which customers of an online wholesaler will stop buying, explain why, suggest a retention action and put a figure on what it brings in.

**Live demo: [churn-retention-mbolmier.streamlit.app](https://churn-retention-mbolmier.streamlit.app)** (the app goes to sleep when nobody visits; one click wakes it up).

An end-to-end churn project on the public Online Retail II dataset. A SQL pipeline in dbt + DuckDB builds one row per customer and monthly cutoff, with a "time travel" test against leakage. A calibrated LightGBM is benchmarked against an RFM rule and a logistic regression under strict time-based validation, and every run is tracked in MLflow. SHAP explains each customer's score, and a business gain curve prices a retention campaign under stated assumptions. An LLM writes a retention brief from each customer's SHAP factors, within a JSON schema and code-level guardrails; its answers are cached in the repository, so the demo needs no API key. Batch scores are served by a FastAPI API and a Streamlit app, in a slim Docker image tested in CI.

## The problem

A UK gift wholesaler sells online, mostly to shops and resellers, and does not see it coming when customers stop ordering. The project answers four questions:

1. Who will leave next quarter?
2. Why?
3. What should be done for each of them?
4. How much is it worth?

**Definition (D-010).**
- **Population.** At each cutoff date (the 1st of the month), the population is the active customers, that is, those who bought in the previous 90 days.
- **Label.** A customer has "churned" if they buy nothing in the following 90 days.
- **No leakage.** The features only see the past of the cutoff, the label only the 90 days that follow it.
- **Three cutoff roles.** Training (10 cutoffs, from 2010-06 to 2011-03), validation (2011-06) and test (2011-09). The label window of one role ends before the cutoff of the next role.

## Results

All figures come from the test cutoff (2011-09-01: 1,919 active customers, 32% churn). It is read only after everything has been frozen on training and validation. It has been read three times, each read declared beforehand, with nothing tuned on it:
- to evaluate the model (D-017);
- after the fix to a customer's value (D-021);
- after "Manual" cancellations were added to the features (D-027).

| model | PR-AUC | ROC-AUC | precision on the riskiest 10% | Brier score |
|---|---|---|---|---|
| Calibrated LightGBM (final model) | 0.561 | 0.756 | 63.0% | 0.180 |
| Logistic regression | 0.543 | 0.754 | 65.1% | 0.199 |
| RFM rule (no learning) | 0.506 | 0.727 | 54.2% | |

- **LightGBM does not demonstrably beat the logistic regression.** The PR-AUC gap is +0.018, with a 95% bootstrap interval of [−0.001, +0.035]. LightGBM beats the RFM rule, with a gap of +0.055 and an interval of [+0.021, +0.087]; the logistic regression also beats it (0.543 vs 0.506). The final model was chosen on validation, and it is not changed based on the test.
- **The probabilities are well calibrated**: 33.0% predicted churn for 31.9% observed.
- **Gain from a call campaign** (chosen assumptions, D-020 and D-021). A call costs £20, keeps 20% of the customers who would have left, and the margin is 30%. A customer is called when their expected gain is positive:
  - **central scenario**: 113 calls (6% of customers), **£1,031 net gain per quarter**;
  - **prudent scenario** (10%, £30, 25%): −£108;
  - **optimistic scenario** (30%, £10, 40%): £15,341.

  Targeting by probability alone brings in nothing: £19 at best with a single call, and a loss from the third call on. The gain depends above all on assumptions that a real campaign with a control group would have to measure.
- **LLM layer** (D-022 to D-024).
  - **Result.** On 50 test customers, 48 first answers from the LLM follow every rule. The other 2 had a headline that was too long, fixed by a retry.
  - **What never happens.** No discount, no invented figure, no factor cited in the wrong direction.
  - **What is missing.** These automatic checks say nothing about how useful the texts are, which needs a human review.

![Gain curve](docs/figures/gain_curve.png)

## The app

Live at [churn-retention-mbolmier.streamlit.app](https://churn-retention-mbolmier.streamlit.app). The list of customers to contact at the latest cutoff (2011-12-10), sorted by the expected gain of a call:

![App overview](docs/figures/app_overview.png)

A customer's page: SHAP factors, chosen action and the text written by the LLM, with its source:

![Customer page](docs/figures/app_customer.png)

## Architecture

```mermaid
flowchart LR
  A["Online Retail II<br/>(UCI zip)"] -->|churn.ingest| B[("DuckDB<br/>raw table")]
  B -->|"dbt: cleaning, cutoffs,<br/>features, labels"| C[("churn_dataset<br/>per customer and cutoff")]
  C -->|"churn.train<br/>training, validation, test"| D["Calibrated LightGBM<br/>MLflow tracking"]
  D -->|churn.explain| E["SHAP factors"]
  D -->|churn.gain| F["Expected gain rule<br/>call, email or nothing"]
  E --> G["Retention brief<br/>LLM + guardrails<br/>versioned cache"]
  F --> G
  G -->|churn.score| H["scores.parquet<br/>cutoff 2011-12-10"]
  H --> I["FastAPI API"]
  H --> J["Streamlit app"]
  I --> K["Docker image<br/>tested in CI"]
  J --> K
```

| stage | what it does | generated report |
|---|---|---|
| ingestion and audit | UCI zip → Parquet → DuckDB, quantified checks | [data_audit.md](docs/data_audit.md) |
| purchase rhythm | choice of the 90-day horizon | [purchase_rhythm.md](docs/purchase_rhythm.md) |
| dbt | cleaning, cutoffs, features per cutoff, labels, leakage tests | dbt and pytest tests |
| models | RFM, logistic regression, LightGBM, calibration, MLflow | [model_report.md](docs/model_report.md) |
| explanations | global and per-customer SHAP | [explanations.md](docs/explanations.md) |
| gain | gain curve, targeting rule | [gain_curve.md](docs/gain_curve.md) |
| LLM | retention briefs, guardrails, evaluation | [llm_evaluation.md](docs/llm_evaluation.md) |
| serving | batch scores, API, app, Docker, CI | this README |

Every choice (decision, rejected alternatives, reason) is explained in [docs/decisions.md](docs/decisions.md).

## Running the project

Requirements: [uv](https://docs.astral.sh/uv/), which installs Python 3.12. On macOS, LightGBM also needs OpenMP: `brew install libomp`.

**Demo only.** The scores, the LLM answers and the reports are versioned, so there is nothing to rebuild:

```bash
uv sync
uv run streamlit run app/streamlit_app.py    # app: http://localhost:8501
uv run uvicorn churn.api:app --reload        # API: http://127.0.0.1:8000/docs
```

**Full pipeline.** It downloads 45 MB of UCI data:

```bash
uv run python -m churn.ingest       # UCI zip -> Parquet -> DuckDB
uv run python -m churn.transform    # dbt: cleaning, cutoffs, features, labels, tests
uv run python -m churn.train        # models, docs/model_report.md, MLflow tracking
uv run python -m churn.explain      # SHAP, docs/explanations.md
uv run python -m churn.gain         # gain curve, docs/gain_curve.md
uv run python -m churn.llm_eval     # retention briefs replayed from the cache, docs/llm_evaluation.md
uv run python -m churn.score        # scores for the 2011-12-10 cutoff -> app_data/scores.parquet
uv run pytest                       # tests, with no real data and no key
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # run history
```

**Asking the LLM for the briefs again.** The model is Claude Opus 5.5 (`claude-opus-5-5`); a live call requires being logged in to the Claude Code CLI. `uv run python -m churn.llm_eval --live` only asks again for the development sample; add `--final` for the test, control and demo samples. The prompt is frozen: changing it on the test is refused without `--second-look`.

**Docker image.** It starts the app by default, or the API:

```bash
docker build -t churn-retention .
docker run --rm -p 8501:8501 churn-retention
docker run --rm -p 8000:8000 churn-retention uvicorn churn.api:app --host 0.0.0.0 --port 8000
```

## About this project

I built this project to learn, hands-on, how a churn model is built and shipped properly: defining a target when the data has none, validating over time without leakage, comparing against simple baselines, turning predictions into a business decision, and putting a model behind an API and an app. It was also a way to practise tools used in industry: dbt and DuckDB for SQL pipelines, scikit-learn and LightGBM, MLflow, SHAP, FastAPI, Streamlit, Docker and GitHub Actions.

I used Claude, an AI assistant, throughout the project: to understand concepts I had not used before, to compare possible approaches and to help write and review the code. The decisions are mine: the churn definition, the validation design, the business assumptions behind the gain curve, the trade-offs between options and what to publish. Each decision is written down with its alternatives in the [decision log](docs/decisions.md).

## Limitations

- **Anonymous customers.** 15% of revenue has no customer ID: those sales fall outside the scope of churn.
- **Label noise.** About 31% of the customers labelled "churned" buy again in the following quarter. Non-contractual churn is never final: what the model predicts is "inactive next quarter".
- **"Manual" lines.** "Manual" cancellations are deducted from a customer's value (D-021) and counted in the cancellation features (D-027). "Manual" sales lines, on the other hand, are still excluded as non-products.
- **December effect.** The model has seen only one December (2010, 58% churn) and applies it to the December 2011 cutoff. Hence a 58% mean probability and 932 profitable calls: the ranking of customers matters more than the level.
- **Simulated gain.**
  - It is computed on a single cutoff: September, the quietest of the year.
  - The success rate of a call is an assumption, not a measurement.
- **LLM.**
  - **Checks.** They verify the rules (discount, figures, factors, budget), not the accuracy of a fact stated without a number: that needs a human review.
  - **Cache.** It only covers the 150 priority customers of the demo; the others get a template text, flagged as such.
  - **Calling the model.** The LLM is called in print mode, through its CLI, with a personal subscription. In production, the calls would go through the API with a key.

## Data and license

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (Daqing Chen, UCI Machine Learning Repository), under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license.
- The raw data is not versioned: `churn.ingest` downloads it.
- The derived files (scores, LLM answers) only use the anonymous customer IDs of the public dataset.

Code under the MIT license (see [LICENSE](LICENSE)).
