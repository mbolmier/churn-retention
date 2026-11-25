# Journal des décisions

Chaque décision : ce qu'on a choisi, les alternatives écartées, pourquoi. Les plus récentes en bas.

## D-001 — Gestion de l'environnement : uv, Python 3.12, `uv.lock` versionné

- **Décision.** uv gère Python et les dépendances. Python est figé en 3.12 (`.python-version`, `requires-python = ">=3.12,<3.13"`). Le fichier `uv.lock` est versionné et la CI lance `uv sync --locked`, qui échoue si le lock n'est plus à jour.
- **Alternatives.** pip + `requirements.txt`, Poetry, conda.
- **Pourquoi.** uv installe en quelques secondes et un seul outil gère à la fois la version de Python et les bibliothèques. Le lock garantit que la CI, la démo et ma machine utilisent exactement les mêmes versions. Python 3.12 parce que LightGBM et SHAP ne sont pas encore fiables sur 3.15.

## D-002 — Structure en `src/` et paquet `churn`

- **Décision.** Le code vit dans `src/churn/` et s'installe comme un paquet ; les tests (`tests/`) importent `churn` comme n'importe quelle bibliothèque.
- **Alternatives.** Scripts à plat à la racine, notebooks.
- **Pourquoi.** Avec `src/`, un test ne peut pas réussir « par hasard » en important un fichier du dossier courant : il teste le paquet réellement installé. Les mêmes fonctions servent ensuite au pipeline, à l'API et à l'appli, sans copier-coller.

## D-003 — Qualité : ruff et pytest

- **Décision.** ruff fait à la fois le lint et le formatage (règles E, F, I, B, UP, SIM ; lignes de 100 caractères). pytest lance les tests.
- **Alternatives.** flake8 + black + isort (trois outils pour le même travail), pylint.
- **Pourquoi.** Un seul outil, très rapide, qui couvre les erreurs courantes, l'ordre des imports et les bugs probables. Les règles choisies attrapent de vrais problèmes sans noyer le code sous les avertissements.

## D-004 — CI GitHub Actions sur chaque PR et sur `main`

- **Décision.** À chaque PR et à chaque push sur `main` : installation verrouillée, `ruff check`, `ruff format --check`, `pytest`. Le build Docker s'ajoutera à l'étape 8.
- **Alternatives.** Hooks pre-commit seuls, CI seulement sur `main`.
- **Pourquoi.** Une PR ne se fusionne que si tout est vert, ce qui empêche de casser `main`. Un hook local se contourne facilement ; la CI non.
- **Précision.** Les actions tierces (ici `astral-sh/setup-uv`) sont figées sur le SHA d'un commit, avec la version en commentaire : un tag peut être déplacé vers du code différent, un SHA non. Les actions maintenues par GitHub (`actions/checkout`) gardent leur tag majeur.

## D-005 — Une branche et une PR par étape

- **Décision.** Chaque étape du plan est développée sur sa propre branche, ouverte en PR, relue puis fusionnée dans `main`.
- **Alternatives.** Commits directs sur `main`.
- **Pourquoi.** La CI valide chaque étape avant fusion, chaque diff est relu avant d'entrer dans `main`, et l'historique GitHub montre une démarche par étapes.
