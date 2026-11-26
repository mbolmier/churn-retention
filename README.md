# churn-retention

> 🚧 Projet en cours de construction.

Prédire quels clients d'un e-commerçant vont arrêter d'acheter, expliquer pourquoi, proposer une action de rétention adaptée et chiffrer le gain attendu.

**English summary.** End-to-end churn project on the Online Retail II dataset: SQL feature pipeline (dbt + DuckDB), LightGBM with time-based validation, SHAP explanations, LLM-generated retention actions, FastAPI scoring service and a Streamlit demo. Work in progress.

## Données

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (Daqing Chen, UCI Machine Learning Repository), sous licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Les données ne sont pas versionnées : le script d'ingestion (à venir) les téléchargera.

## Lancer le projet

```bash
uv sync                                  # Python 3.12 et dépendances
uv run python -m churn.ingest            # zip UCI -> Parquet -> DuckDB
uv run python -m churn.transform         # dbt : nettoyage, coupures, features, labels
uv run python -m churn.train             # modèles, rapport docs/model_report.md
uv run python -m churn.explain           # SHAP, rapport docs/explanations.md
uv run python -m churn.gain              # courbe de gain, rapport docs/gain_curve.md
uv run python -m churn.llm_eval          # actions de rétention (LLM), rejouées depuis le cache
uv run python -m churn.llm_eval --live   # mise au point : demande à Claude l'échantillon de validation seul
uv run python -m churn.llm_eval --live --final   # prompt figé : test, contrôle et démo (connexion Claude Code)
uv run python -m churn.score             # scores de la coupure 2011-12-10 -> app_data/scores.parquet
uv run uvicorn churn.api:app --reload    # API de scoring : http://127.0.0.1:8000/docs
uv run streamlit run app/streamlit_app.py   # appli : http://localhost:8501
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # suivi des essais
```

Sur macOS, LightGBM a besoin d'OpenMP : `brew install libomp`.

Image Docker (appli par défaut, ou l'API) :

```bash
docker build -t churn-retention .
docker run --rm -p 8501:8501 churn-retention
docker run --rm -p 8000:8000 churn-retention uvicorn churn.api:app --host 0.0.0.0 --port 8000
```

## Licence

Code sous licence MIT (voir [LICENSE](LICENSE)).
