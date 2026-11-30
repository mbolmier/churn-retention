# churn-retention

[![CI](https://github.com/mbolmier/churn-retention/actions/workflows/ci.yml/badge.svg)](https://github.com/mbolmier/churn-retention/actions/workflows/ci.yml)

Prédire quels clients d'un grossiste en ligne vont arrêter d'acheter, expliquer pourquoi, proposer une action de rétention et chiffrer ce qu'elle rapporte.

**Démo en ligne : [churn-retention-mbolmier.streamlit.app](https://churn-retention-mbolmier.streamlit.app)** (l'appli se met en veille sans visite ; un clic la réveille).

> **English summary.**
> - **Data and pipeline.** An end-to-end churn project on the public Online Retail II dataset (a UK online wholesaler of gifts, mostly B2B). A SQL pipeline in dbt + DuckDB builds one row per customer and monthly cutoff, with a "time travel" test against leakage.
> - **Model.** LightGBM, benchmarked against an RFM rule and a logistic regression under strict time-based validation (train, validation and test cutoffs). It is calibrated, and every run is tracked in MLflow.
> - **Explanation and value.** SHAP explanations per customer, and a business gain curve under stated assumptions.
> - **LLM layer.** An LLM writes a retention brief from each customer's SHAP factors. It works within a JSON schema and code-level guardrails, and its answers are cached in the repository, so the demo needs no API key.
> - **Serving.** Batch scores are served by a FastAPI API and a Streamlit app ([live demo](https://churn-retention-mbolmier.streamlit.app)), in a slim Docker image tested in CI.
> - **Honest results.** On the test cutoff (read three times, each read declared beforehand), LightGBM (PR-AUC 0.561) is not significantly better than the logistic regression (0.543); both beat the RFM rule (0.506). A sales-call campaign targeted by expected gain nets about £1,030 per quarter in the central scenario, and loses money in the prudent one.

## Le problème

Un grossiste britannique de cadeaux vend en ligne, surtout à des boutiques et à des revendeurs, et ne voit pas venir les clients qui cessent de commander. Le projet répond à quatre questions :

1. Qui va partir au prochain trimestre ?
2. Pourquoi ?
3. Que faire pour chacun ?
4. Combien cela rapporte-t-il ?

**Définition (D-010).**
- **Population.** À chaque date de coupure (le 1er du mois), on regarde les clients actifs, c'est-à-dire ceux qui ont acheté dans les 90 jours précédents.
- **Label.** Un client est « parti » s'il n'achète rien dans les 90 jours suivants.
- **Sans fuite.** Les features ne voient que le passé de la coupure, le label seulement les 90 jours qui la suivent.
- **Trois rôles de coupure.** Entraînement (10 coupures, de 2010-06 à 2011-03), validation (2011-06) et test (2011-09). La fenêtre de label d'un rôle se termine avant la coupure du rôle suivant.

## Résultats

Tous les chiffres viennent de la coupure de test (2011-09-01 : 1 919 clients actifs, 32 % de départs). On ne la lit qu'après avoir tout figé sur l'entraînement et la validation. Elle a été lue trois fois, chaque lecture déclarée d'avance et sans rien régler d'après elle :
- pour évaluer le modèle (D-017) ;
- après la correction de la valeur d'un client (D-021) ;
- après l'ajout des annulations « Manual » aux features (D-027).

| modèle | PR-AUC | ROC-AUC | précision sur les 10 % les plus à risque | score de Brier |
|---|---|---|---|---|
| LightGBM calibré (modèle final) | 0,561 | 0,756 | 63,0 % | 0,180 |
| Régression logistique | 0,543 | 0,754 | 65,1 % | 0,199 |
| Règle RFM (sans apprentissage) | 0,506 | 0,727 | 54,2 % | |

- **LightGBM ne bat pas la logistique de façon démontrable.** L'écart de PR-AUC est de +0,018, avec un intervalle bootstrap à 95 % de [−0,001 ; +0,035]. LightGBM bat la règle RFM, avec un écart de +0,055 et un intervalle de [+0,021 ; +0,087] ; la logistique la devance aussi (0,543 contre 0,506). Le modèle final a été choisi sur la validation, et on n'en change pas d'après le test.
- **Les probabilités sont bien calibrées** : 33,0 % de départs prédits pour 31,9 % observés.
- **Gain d'une campagne d'appels** (hypothèses retenues, D-020 et D-021). Un appel coûte 20 £, retient 20 % des clients qui seraient partis, et la marge est de 30 %. On appelle un client quand son gain espéré est positif :
  - **scénario central** : 113 appels (6 % des clients), **1 031 £ de gain net par trimestre** ;
  - **scénario prudent** (10 %, 30 £, 25 %) : −108 £ ;
  - **scénario optimiste** (30 %, 10 £, 40 %) : 15 341 £.

  Cibler par probabilité seule ne rapporte rien : 19 £ au mieux avec un seul appel, et une perte dès le troisième. Le gain dépend surtout d'hypothèses qu'une vraie campagne avec un groupe témoin devrait mesurer.
- **Couche LLM** (D-022 à D-024).
  - **Résultat.** Sur 50 clients du test, 48 premières réponses du LLM respectent toutes les règles. Les 2 autres avaient une phrase de synthèse trop longue, corrigée par une relance.
  - **Ce qui n'arrive jamais.** Aucune remise, aucun chiffre inventé, aucun facteur cité à contresens.
  - **Ce qui manque.** Ces contrôles automatiques ne disent rien de l'utilité des textes, qui demande une relecture humaine.

![Courbe de gain](docs/figures/gain_curve.png)

## L'appli

En ligne sur [churn-retention-mbolmier.streamlit.app](https://churn-retention-mbolmier.streamlit.app). Liste des clients à contacter à la dernière coupure (2011-12-10), triée par gain espéré d'un appel :

![Vue d'ensemble de l'appli](docs/figures/app_overview.png)

Fiche d'un client : facteurs SHAP, action choisie et texte rédigé par le LLM, avec son origine :

![Fiche d'un client](docs/figures/app_customer.png)

## Architecture

```mermaid
flowchart LR
  A["Online Retail II<br/>(zip UCI)"] -->|churn.ingest| B[("DuckDB<br/>table brute")]
  B -->|"dbt : nettoyage, coupures,<br/>features, labels"| C[("churn_dataset<br/>client × coupure")]
  C -->|"churn.train<br/>entraînement, validation, test"| D["LightGBM calibré<br/>suivi MLflow"]
  D -->|churn.explain| E["Facteurs SHAP"]
  D -->|churn.gain| F["Règle du gain espéré<br/>appel, e-mail ou rien"]
  E --> G["Fiche d'action<br/>LLM + garde-fous<br/>cache versionné"]
  F --> G
  G -->|churn.score| H["scores.parquet<br/>coupure 2011-12-10"]
  H --> I["API FastAPI"]
  H --> J["Appli Streamlit"]
  I --> K["Image Docker<br/>testée en CI"]
  J --> K
```

| étape | ce qu'elle fait | rapport généré |
|---|---|---|
| ingestion et audit | zip UCI → Parquet → DuckDB, contrôles chiffrés | [data_audit.md](docs/data_audit.md) |
| rythme d'achat | choix de l'horizon de 90 jours | [purchase_rhythm.md](docs/purchase_rhythm.md) |
| dbt | nettoyage, coupures, features par coupure, labels, tests anti-fuite | tests dbt et pytest |
| modèles | RFM, logistique, LightGBM, calibration, MLflow | [model_report.md](docs/model_report.md) |
| explications | SHAP global et par client | [explanations.md](docs/explanations.md) |
| gain | courbe de gain, règle de ciblage | [gain_curve.md](docs/gain_curve.md) |
| LLM | fiches d'action, garde-fous, évaluation | [llm_evaluation.md](docs/llm_evaluation.md) |
| service | scores par lot, API, appli, Docker, CI | ce README |

Chaque choix (décision, alternatives écartées, raison) est expliqué dans [docs/decisions.md](docs/decisions.md).

## Lancer le projet

Prérequis : [uv](https://docs.astral.sh/uv/), qui installe Python 3.12. Sur macOS, LightGBM a aussi besoin d'OpenMP : `brew install libomp`.

**Démo seule.** Les scores, les réponses du LLM et les rapports sont versionnés, donc il n'y a rien à reconstruire :

```bash
uv sync
uv run streamlit run app/streamlit_app.py    # appli : http://localhost:8501
uv run uvicorn churn.api:app --reload        # API : http://127.0.0.1:8000/docs
```

**Pipeline complet.** Il télécharge 45 Mo de données UCI :

```bash
uv run python -m churn.ingest       # zip UCI -> Parquet -> DuckDB
uv run python -m churn.transform    # dbt : nettoyage, coupures, features, labels, tests
uv run python -m churn.train        # modèles, docs/model_report.md, suivi MLflow
uv run python -m churn.explain      # SHAP, docs/explanations.md
uv run python -m churn.gain         # courbe de gain, docs/gain_curve.md
uv run python -m churn.llm_eval     # fiches d'action rejouées depuis le cache, docs/llm_evaluation.md
uv run python -m churn.score        # scores de la coupure 2011-12-10 -> app_data/scores.parquet
uv run pytest                       # tests, sans données réelles ni clé
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # historique des essais
```

**Redemander les fiches au LLM.** Le modèle utilisé est Claude Opus 5.5 (`claude-opus-5-5`) ; un appel en direct demande d'être connecté à la CLI Claude Code. `uv run python -m churn.llm_eval --live` ne redemande que l'échantillon de mise au point ; il faut ajouter `--final` pour le test, le contrôle et la démo. Le prompt est figé : en changer sur le test est refusé sans `--second-look`.

**Image Docker.** Elle lance l'appli par défaut, ou l'API :

```bash
docker build -t churn-retention .
docker run --rm -p 8501:8501 churn-retention
docker run --rm -p 8000:8000 churn-retention uvicorn churn.api:app --host 0.0.0.0 --port 8000
```

## Limites

- **Clients anonymes.** 15 % du chiffre d'affaires n'a pas d'identifiant client : ces ventes sortent du périmètre du churn.
- **Bruit du label.** Environ 31 % des clients étiquetés « partis » rachètent au trimestre suivant. Le churn hors contrat n'est jamais définitif : on prédit « inactif au prochain trimestre ».
- **Lignes « Manual ».** Les annulations « Manual » sont déduites de la valeur d'un client (D-021) et comptées dans les features d'annulation (D-027). Les lignes « Manual » de vente, elles, restent écartées comme des non-produits.
- **Effet décembre.** Le modèle n'a vu qu'un seul mois de décembre (2010, 58 % de départs) et l'applique à la coupure de décembre 2011. D'où 58 % de probabilité moyenne et 932 appels rentables : c'est l'ordre des clients qui compte, plus que le niveau.
- **Gain simulé.**
  - Il est calculé sur une seule coupure : septembre, la plus calme de l'année.
  - Le taux de succès d'un appel est une hypothèse, pas une mesure.
- **LLM.**
  - **Contrôles.** Ils vérifient les règles (remise, chiffres, facteurs, budget), pas l'exactitude d'un fait énoncé sans chiffre : cela demande une relecture humaine.
  - **Cache.** Il ne couvre que les 150 clients prioritaires de la démo ; les autres reçoivent un texte modèle, signalé comme tel.
  - **Appel du modèle.** Le LLM est appelé en mode script, par sa CLI, avec un abonnement personnel. En production, on passerait par l'API avec une clé.

## Données et licence

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (Daqing Chen, UCI Machine Learning Repository), sous licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Les données brutes ne sont pas versionnées : `churn.ingest` les télécharge.
- Les fichiers dérivés (scores, réponses du LLM) n'utilisent que les identifiants clients anonymes du jeu public.

Code sous licence MIT (voir [LICENSE](LICENSE)).
