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

## D-006 — Ingestion « ELT » : aucune ligne filtrée avant dbt

- **Décision.** L'ingestion télécharge le zip s'il manque, lit les deux feuilles, renomme les colonnes et fixe les types. Elle ne supprime ni ne corrige aucune ligne. Tout le nettoyage se fera en SQL dans dbt (étape 4).
- **Alternatives.** Nettoyer directement en pandas pendant l'ingestion (approche « ETL »).
- **Pourquoi.** Les données brutes restent intactes : l'audit mesure ce qui a vraiment été publié, et chaque règle de nettoyage est écrite une seule fois, en SQL versionné et testé. Si une règle change, on relance dbt sans relire l'Excel.

## D-007 — Cache Parquet, puis table brute `raw.online_retail` dans DuckDB

- **Décision.** Le xlsx (≈ 33 s de lecture) n'est lu qu'une fois et mis en cache dans `data/interim/online_retail_ii.parquet` (11 Mo). DuckDB recrée ensuite la table `raw.online_retail` depuis ce fichier, en moins d'une seconde. `--rebuild` force la relecture de l'Excel. Le téléchargement passe par un fichier temporaire, renommé seulement si c'est bien un zip.
- **Alternatives.** Relire l'Excel à chaque fois ; lire l'Excel directement avec l'extension Excel de DuckDB ; une base serveur (PostgreSQL).
- **Pourquoi.** Parquet est colonnaire, typé et compressé : c'est le format d'échange standard en data. DuckDB est un moteur SQL analytique sans serveur, dans un simple fichier, ce qui suffit largement pour un million de lignes. Lire l'Excel avec pandas permet de forcer les types colonne par colonne ; l'inférence automatique de DuckDB aurait été risquée sur des colonnes mixtes.

## D-008 — Types et traçabilité des lignes

- **Décision.** `invoice` et `stock_code` sont stockés en texte, `customer_id` en entier qui accepte les valeurs manquantes, `invoice_date` en timestamp. Chaque ligne garde `source_sheet` et `source_row`, son numéro de ligne dans l'Excel.
- **Alternatives.** Laisser pandas deviner les types.
- **Pourquoi.** Les factures et les codes mélangent chiffres et lettres (`C489449`, `85123A`). Deviné en nombre, `489434` deviendrait `489434.0` et le préfixe `C` des annulations casserait la colonne. Les deux colonnes de traçabilité permettent de remonter n'importe quelle ligne jusqu'au fichier, et de prouver que la période en double entre les deux feuilles est une copie exacte.

## D-009 — Audit de qualité écrit en code, rapport versionné

- **Décision.** `uv run python -m churn.audit` exécute des contrôles SQL (doublons, chevauchement des feuilles, valeurs manquantes, annulations, codes non-produits, anomalies de prix et de quantité) et écrit `docs/data_audit.md`. Chaque contrôle est testé sur un mini fichier synthétique où chaque piège apparaît une fois.
- **Alternatives.** Un notebook d'exploration.
- **Pourquoi.** Le rapport se régénère en une commande, et ses chiffres justifient chaque règle de nettoyage de l'étape 4. Un notebook ne se teste pas et vieillit dès que les données changent.

## D-010 — Définition du churn : N = 90 jours, clients actifs, nouveaux clients gardés (décision métier)

- **Décision.** À une date de coupure, on score les clients **actifs** : ceux qui ont acheté au moins une fois dans les 90 jours précédents (population B). Un client est **parti** (churn = 1) s'il n'achète rien dans les 90 jours qui suivent la coupure. Un achat = un jour avec au moins une ligne de vente d'un produit ; une annulation ultérieure ne l'efface pas. Les nouveaux clients (un seul jour d'achat dans les 180 jours avant la coupure, voir D-014) restent dans la population ; leurs métriques seront aussi publiées à part.
- **Alternatives.** N = 60 jours (41 % des « partis » rachètent dans les 90 jours suivants : trop de faux départs), N = 120 (7 coupures d'entraînement seulement), N = 180 (1 coupure d'entraînement). Population A, tous les acheteurs des 12 derniers mois : taux de churn de 55-66 %, car beaucoup sont déjà dormants. Exclure les acheteurs à un seul achat.
- **Pourquoi.** 81 % des retours ont lieu en moins de 90 jours, et un trimestre est un cycle d'achat naturel en B2B. Scorer les actifs permet de prédire un vrai passage d'actif à inactif, sur lequel une action de rétention peut encore jouer ; les dormants relèvent d'une campagne de reconquête. Le deuxième achat d'un nouveau client est un levier classique : on ne l'exclut pas. Limite assumée : environ 31 % des clients étiquetés partis rachètent dans le trimestre suivant. Le churn hors contrat n'est jamais définitif ; on prédit « inactif au prochain trimestre ».

## D-011 — Coupures mensuelles en trois rôles : entraînement, validation, test

- **Décision.** Coupures au 1er de chaque mois à partir du 2010-06-01. Test : la dernière coupure dont la fenêtre de 90 jours tient dans les données (2011-09-01). Validation : la dernière coupure dont la fenêtre se termine avant le test (2011-06-01). Entraînement : les coupures dont la fenêtre se termine avant la validation (10 coupures, de 2010-06-01 à 2011-03-01). Les coupures intermédiaires, dont la fenêtre chevaucherait la suivante, sont écartées.
- **Alternatives.** Partir de 2010-12-01 (un an d'historique, mais 4 coupures d'entraînement et aucune avant Noël). Pas de coupure de validation. Validation croisée aléatoire ou groupée par client.
- **Pourquoi.** Le churn est très saisonnier (31 % en septembre 2010 contre 58 % en décembre, coupures d'entraînement uniquement) : l'entraînement doit contenir la saison du test, ce qu'offre le départ en juin 2010. La validation sert à régler l'arrêt anticipé, la calibration et les seuils sans jamais toucher au test. Avec des fenêtres qui se chevauchent, toute validation aléatoire laisserait le modèle voir des achats qui font le label d'un autre exemple. Contrepartie : les premières coupures n'ont que six mois d'historique, donc les features utilisent des fenêtres de 180 jours au plus.

## D-012 — Règles de nettoyage (modèle `stg_transactions`)

- **Décision.** À partir des 1 067 371 lignes brutes, on applique, dans l'ordre :
  - suppression des copies exactes : la période en double entre les deux feuilles (22 523 lignes) et les répétitions dans une même feuille (11 812) ;
  - lignes sans Customer ID retirées ;
  - factures d'ajustement « A » retirées ;
  - codes non-produits retirés (POST, M, frais bancaires…) ;
  - prix nuls ou négatifs retirés ;
  - quantité cohérente avec le type de facture : positive pour une vente, négative pour une annulation.

  Il reste 794 163 lignes, dont 17 586 lignes d'annulation conservées.
- **Alternatives.** Garder les doublons internes à une feuille (ce pourraient être de vraies lignes répétées) ; supprimer les annulations ; garder les frais de port dans le CA.
- **Pourquoi.** Chaque règle s'applique ligne par ligne, sans calcul sur l'historique d'un client, donc aucune ne fait entrer d'information future. Le churn se définit par client : une ligne sans client est inutilisable (c'est 15 % du CA, une limite du projet). Les doublons internes ne représentent que 1,1 % des lignes et ressemblent à des doubles exports, donc on les supprime. Les annulations sont gardées pour les features (taux d'annulation), à leur propre date. Les frais et ajustements ne disent rien du comportement d'achat.

## D-013 — Pipeline dbt en couches, features et labels séparés, test « voyage dans le temps »

- **Décision.** Le pipeline dbt est organisé en trois couches :
  - `staging` : `stg_transactions`, le nettoyage ;
  - `intermediate` : `int_purchase_days` (jours d'achat), `int_cutoffs` (coupures et rôles), `int_customer_cutoffs` (population) ;
  - `marts` : `customer_features`, `churn_labels` et `churn_dataset` (la jointure des deux, seule table lue par l'entraînement).

  Les coupures sont paramétrées par des variables dbt : N, première coupure, fin des données. Une coupure « score » au 2011-12-10, sans label, fait passer la démo par le même pipeline que l'entraînement. Les features utilisent des fenêtres de 30, 90 et 180 jours :
  - récence, ancienneté et nombre de jours d'achat ;
  - factures, chiffre d'affaires, panier moyen et produits distincts ;
  - annulations ;
  - écart moyen entre achats et ratio de retard (récence / écart moyen) ;
  - pays et mois de la coupure.
- **Alternatives.** Features en pandas ; une seule requête pour les features et le label ; coupures déduites des données.
- **Pourquoi.**
  - **Séparation features / labels.** `customer_features` ne lit que les transactions d'avant la coupure (une seule ligne de jointure le garantit) ; `churn_labels` ne lit que la fenêtre qui suit. La séparation est visible dans le code.
  - **Tests dbt.** Ils vérifient l'unicité, les rôles des coupures, l'absence d'achat postérieur à la coupure dans les features et des labels présents partout sauf au score.
  - **Tests pytest sur données synthétiques.** Ils vérifient que le SQL reproduit exactement l'analyse pandas de l'étape 3, et sur les données réelles les 12 coupures concordent. Le test « voyage dans le temps » recalcule les features d'une coupure sur des données coupées juste avant elle, et elles doivent être identiques. Les deux tests (le test dbt et le voyage dans le temps) ont été vérifiés en introduisant volontairement deux fuites : une feature qui voit les achats futurs, puis des annulations futures.

## D-014 — Correction après relecture : toutes les features regardent 180 jours au plus

- **Décision.** Les features qui utilisaient tout l'historique avant la coupure sont ramenées à 180 jours :
  - l'ancienneté devient `tenure_days_capped`, plafonnée à 180 jours ;
  - le statut « un seul achat », l'écart moyen entre achats et le ratio de retard sont calculés sur 180 jours ;
  - le nombre total de jours d'achat est retiré (`n_purchase_days_180d` le remplace).

  Un « nouveau client » devient donc un client avec un seul jour d'achat dans les 180 jours avant la coupure.
- **Alternatives.** Garder l'historique complet ; repousser la première coupure à décembre 2010 pour avoir un an d'historique partout (D-011 a écarté cette option).
- **Pourquoi.** Les données commencent le 2009-12-01 : la première coupure ne voit que 182 jours d'historique, le test 639. Avec l'historique complet, l'ancienneté maximale passait de 182 jours (première coupure) à 639 (test), et la part de clients « à un seul achat » de 36 % à 12 %. Ce n'était pas une fuite, mais une dérive : un modèle à arbres ne sait pas extrapoler au-delà des valeurs vues à l'entraînement, et les clients antérieurs à décembre 2009 passaient à tort pour nouveaux. Après correction, la part de clients à un seul achat est de 34 % en entraînement, 40 % en validation et 33 % en test.

  La relecture a aussi montré que le test « voyage dans le temps » ne couvrait ni les lignes datées pile un jour de coupure, ni un changement de pays, ni plusieurs produits. Le jeu synthétique les contient désormais. Deux fuites volontaires, une annulation du jour de coupure et un pays pris sur tout l'historique, sont maintenant détectées.

## D-015 — Features du modèle : une liste explicite, `cutoff_month` testé à part

- **Décision.** Le modèle lit 18 colonnes de comportement de `marts.churn_dataset`, listées une par une dans `churn.modeling.BEHAVIOUR_FEATURES` :
  - récence, ancienneté plafonnée et statut « un seul achat » ;
  - jours d'achat sur 30, 90 et 180 jours, factures sur 90 et 180 jours ;
  - chiffre d'affaires sur 90 et 180 jours, panier moyen, produits distincts ;
  - annulations (nombre, montant, taux) ;
  - écart moyen entre achats, ratio de retard ;
  - client britannique ou non.

  Sont exclus : `customer_id`, `cutoff_date`, `split`, `last_purchase_day` (une date, qui repère la coupure), `last_country` (texte, remplacé par `is_uk`) et bien sûr `churned`. Un test vérifie que les deux listes ne se croisent pas. Les booléens deviennent 0/1. L'écart moyen et le ratio de retard sont vides pour les clients à un seul achat (exactement eux) : LightGBM gère ces valeurs vides, la régression logistique les remplace par la médiane d'entraînement, et `is_one_time_buyer` dit déjà au modèle qu'elles manquaient. `cutoff_month` est évalué avec et sans, sur la validation ; il n'est gardé que s'il améliore la PR-AUC de validation.
- **Alternatives.** Prendre toutes les colonnes sauf une liste noire (`select *`) ; encoder le pays (37 valeurs, dont beaucoup très rares) ; garder `cutoff_month` d'office.
- **Pourquoi.** Une liste blanche ne laisse entrer aucune nouvelle colonne par accident si le pipeline dbt évolue. Dans une même coupure, `cutoff_month` a la même valeur pour tous les clients : il ne peut pas changer leur ordre, seulement le niveau des probabilités (ou des interactions). À l'entraînement, il sert surtout à reconnaître la coupure (10 mois distincts) et à apprendre le taux de churn d'une saison observée une seule fois. C'est utile si la saison se répète, risqué sinon : on le juge sur la validation.

## D-016 — Baselines : règle RFM sans apprentissage et régression logistique

- **Décision.** Deux références que LightGBM doit battre :
  - **Règle RFM.** Pour chaque client, son rang (percentile) parmi les lignes d'entraînement en récence (plus c'est ancien, plus c'est risqué), en fréquence (`n_purchase_days_180d`) et en montant (`sales_180d`, moins c'est élevé, plus c'est risqué). Le risque est la moyenne des trois rangs. La règle n'utilise jamais le label ; seules les distributions d'entraînement servent de référence.
  - **Régression logistique.** Les comptages et montants (et le ratio de retard) passent par `log1p`, les valeurs vides sont remplacées par la médiane, puis tout est standardisé. Chaque étape est ajustée sur `split = 'train'` seulement (pipeline scikit-learn). La force de régularisation `C` est choisie parmi {0,01 ; 0,1 ; 1 ; 10} sur la PR-AUC de validation.
- **Alternatives.** Quintiles RFM 1-5 (beaucoup d'ex-æquo, ce qui fausse le top 10 %) ; la récence seule ; pas de régression logistique.
- **Pourquoi.** La règle RFM est ce qu'un commercial ferait sans data science : si le modèle ne la bat pas, il ne sert à rien. La régression logistique montre ce que l'on gagne avec un modèle simple et lisible. Les rangs continus évitent les ex-æquo des quintiles. Le `log1p` ramène les montants très asymétriques (de 1 £ à 180 000 £) à une échelle où un modèle linéaire peut les utiliser.

## D-017 — LightGBM : réglages, calibration et seuil sur la validation, test lu une seule fois

- **Décision.**
  - **Grille.** 6 réglages (`num_leaves` ∈ {7, 15, 31} × `min_child_samples` ∈ {20, 100}), avec un taux d'apprentissage de 0,03 et un sous-échantillonnage de 80 % des lignes et des colonnes. Chaque modèle est entraîné sur train et s'arrête quand la log loss de la validation (2011-06-01) ne baisse plus pendant 100 arbres. On garde le réglage qui a la meilleure PR-AUC de validation.
  - **Modèle final.** C'est le meilleur candidat de validation (logistique ou LightGBM, avec ou sans `cutoff_month`).
  - **Calibration.** Une calibration de Platt (une régression logistique à 2 paramètres sur le score brut du modèle) est ajustée sur la validation.
  - **Seuil.** Le seuil de décision maximise le F1 sur la validation (probabilités calibrées), puis il est figé. Le seuil métier viendra à l'étape 6, des hypothèses de coût.
  - **Test.** Le test (2011-09-01) n'est lu qu'à la fin, une fois tout figé. Le code le garantit : la fonction de sélection ne reçoit ni le test ni son label.
  - **Pas de réentraînement.** On ne réentraîne pas sur train + validation.
- **Alternatives.** Isotonic (une courbe en escalier, trop libre pour 1 957 lignes) ; pas de calibration ; réentraînement final sur train + validation (autorisé par la méthode) ; recherche d'hyperparamètres plus large (Optuna).
- **Pourquoi.** L'arrêt anticipé et la grille réglés sur une coupure future, jamais vue à l'entraînement, imitent l'usage réel. Platt ne déplace que le niveau et la pente des probabilités : il ne peut pas surapprendre 1 957 lignes. Un réentraînement donnerait un modèle différent de celui que la calibration et le seuil ont vu, et rien ne permettrait de vérifier ce nouveau couple sans toucher au test. Il n'apporterait qu'une coupure de plus (8 % des lignes). Une grande recherche d'hyperparamètres sur une seule coupure de validation surapprendrait cette coupure. Limite assumée : la validation sert à la fois à l'arrêt anticipé, à la sélection et à la calibration, donc ses scores sont optimistes ; seul le test est un chiffre honnête.
- **Résultat sur la validation (écrit avant de lire le test).** Les 20 candidats se tiennent en 0,01 de PR-AUC :
  - meilleur LightGBM avec `cutoff_month` (`num_leaves` = 15, `min_child_samples` = 100, 308 arbres) : 0,703 ;
  - meilleur LightGBM sans le mois : 0,701 ;
  - meilleure logistique : 0,699 (`C` = 0,01, sans le mois) ;
  - règle RFM : 0,672.

  Selon la règle fixée d'avance, le modèle final est le LightGBM avec `cutoff_month` (log loss de validation 0,551 contre 0,556 sans le mois). Calibration de Platt : a = 1,08, b = 0,15 (presque l'identité). Seuil F1 : 0,37. L'écart avec la logistique est de l'ordre du bruit sur 1 957 lignes, et il est flatté parce que l'arrêt anticipé a vu la validation : c'est le test qui dira si LightGBM apporte quelque chose.
- **Résultat sur le test, et ce qu'on n'en fait pas.**
  - LightGBM avec le mois fait 0,554 de PR-AUC, la logistique 0,545 (écart +0,009, intervalle bootstrap à 95 % [−0,009 ; +0,025]) et la règle RFM 0,506 (écart +0,048 [+0,015 ; +0,079]). LightGBM n'est pas meilleur que la logistique de façon démontrable ; les deux battent la règle RFM.
  - Le LightGBM sans le mois fait 0,559, un écart de l'ordre du bruit. On ne change pas de modèle pour autant : choisir d'après le test, ce serait régler sur le test. Le mois améliore surtout la calibration (score de Brier 0,181 contre 0,196 ; churn prédit 32,9 % pour 31,9 % observé).
  - Les relectures anti-fuite ont noté que `churn.train` a tourné trois fois : deux fois avant le premier rapport, puis une fois pour le régénérer après correction de son texte. Les modèles, les choix et les chiffres étaient identiques (graines fixes) et rien n'a été réglé entre les exécutions.

## D-018 — Évaluation sur le test et suivi des essais avec MLflow

- **Décision.**
  - **Métriques du test.** PR-AUC (métrique principale), ROC-AUC, précision et lift sur les 10 % de clients les plus à risque, score de Brier et tableau de calibration (taux prédit contre taux observé par décile). Le seuil figé donne en plus précision, rappel et part de clients signalés.
  - **Segments.** Toutes ces métriques sont aussi calculées pour les clients à un seul achat et pour les habitués.
  - **Suivi.** Chaque essai est enregistré dans MLflow en local : paramètres, métriques de validation, puis une exécution finale avec les métriques du test, le rapport et les figures. La base (`mlflow.db`, `mlruns/`) reste hors dépôt.
  - **Sorties.** `uv run python -m churn.train` régénère `docs/model_report.md` et enregistre le modèle dans `data/models/`.
- **Alternatives.** L'accuracy ou la ROC-AUC seule ; un suivi des essais dans un tableur ; un serveur MLflow.
- **Pourquoi.** Avec 32 % de churn au test, la PR-AUC mesure directement la qualité de la liste de clients à relancer, là où la ROC-AUC reste flatteuse. La précision sur le top 10 % correspond à une campagne de taille fixe. La calibration compte parce que l'étape 6 multipliera des probabilités par des montants. Les segments montrent si le modèle sait quelque chose des nouveaux clients, sur qui l'historique est mince. MLflow garde la trace de chaque essai, ce qui évite de choisir de mémoire le « meilleur » résultat.

## D-019 — Explications SHAP : globales et par client, effet de saison mis à part

- **Décision.**
  - **Méthode.** On explique le modèle final avec SHAP (`TreeExplainer`, exact pour les arbres), dans l'échelle du score brut (log-odds), avant la calibration. Les contributions d'un client s'y additionnent exactement : valeur de base + somme des contributions = score du client. La calibration de Platt ne fait que multiplier ce score par a = 1,08 puis ajouter b, donc l'ordre et le sens des contributions restent les mêmes.
  - **Vue globale.** Sur la coupure de test : importance (moyenne des |contributions|) et nuage de points qui montre dans quel sens chaque feature pousse le risque. SHAP n'utilise que les features, jamais le label : l'expliquer sur le test ne règle rien.
  - **Vue par client.** Les 3 facteurs qui augmentent le plus le risque et les 3 qui le réduisent le plus, avec la valeur de la feature.
  - **Effet de saison.** La contribution de `cutoff_month` est sortie de cette liste et affichée comme « effet de saison », commun à toute la coupure.
- **Alternatives.** L'importance native de LightGBM (nombre de découpes ou gain, sans sens ni lecture par client) ; l'importance par permutation (globale seulement) ; LIME (approximation locale, instable d'un essai à l'autre) ; expliquer les probabilités calibrées (les contributions ne s'additionnent plus).
- **Pourquoi.** SHAP donne la même lecture globale et individuelle, avec un sens (le facteur pousse vers le départ ou vers la fidélité), ce dont l'étape 7 a besoin pour proposer une action. Dans une coupure, `cutoff_month` vaut la même chose pour tous les clients : c'est la feature la plus « importante » au test (moyenne |SHAP| 0,59), mais elle dit seulement que les clients actifs fin août reviennent presque tous acheter pendant le pic d'avant Noël (septembre à novembre, le trimestre le plus fort de l'année), d'où le churn le plus bas de toutes les coupures. Ce n'est pas un levier commercial, donc on ne la présente pas comme une raison propre au client.

## D-020 — Courbe de gain : hypothèses chiffrées (décision métier de Martin) et règle de ciblage

- **Décision.**
  - **Simulation.** Elle porte sur la coupure de test (2011-09-01), avec le modèle final figé. Pour chaque client contacté :
    - s'il serait vraiment parti, l'action le retient avec une probabilité **s** et protège sa **valeur** ;
    - qu'il parte ou non, l'appel coûte **c**.
  - **Calcul.** CA protégé = s × valeur, sommé sur les clients contactés partis. Gain net = marge **m** × CA protégé − c × nombre de clients contactés.
  - **Valeur d'un client retenu.** Son CA des 90 jours avant la coupure, pris comme estimation du trimestre suivant. Il est connu à la coupure. Corrigé par D-021 : c'est désormais le CA net de toutes les annulations, lignes « Manual » comprises.
  - **Hypothèses retenues par Martin** (scénario central, appel seul, sans remise) : s = 20 %, c = 20 £, m = 30 %. Sensibilité : un scénario prudent (10 %, 30 £, 25 %) et un optimiste (30 %, 10 £, 40 %).
  - **Règle de ciblage.** On contacte un client si son gain espéré est positif : p × s × m × valeur > c, avec p la probabilité calibrée. Les clients sont classés par ce gain espéré. La courbe par probabilité seule et le ciblage au hasard sont tracés pour comparaison.
- **Alternatives.** Une remise de 5 % sur la commande suivante, accordée aussi aux clients qui seraient restés (option B, écartée par Martin). La valeur comme CA réel du trimestre suivant (inconnue au moment de décider, et nulle pour les partants). Un ciblage à taille fixe (top 10 %). Un seuil choisi au maximum de la courbe du test.
- **Pourquoi.** Un appel commercial est l'action la plus simple à défendre en B2B, et son coût est clair. La règle du gain espéré découle des hypothèses : elle ne se règle pas sur le test, contrairement à un seuil choisi au sommet de la courbe observée. Elle utilise la probabilité calibrée, d'où l'intérêt de la calibration (D-017). Classer par gain espéré plutôt que par probabilité seule fait passer d'abord les gros clients à risque, ce que la courbe permet de vérifier.
- **Limites assumées.** Le taux de succès est une hypothèse, pas une mesure : seule une campagne avec un groupe témoin le mesurerait. La valeur du trimestre précédent surestime celle des clients qui ralentissaient déjà. Le gain est simulé sur une seule coupure, celle de septembre, où le churn est le plus bas de l'année (le trimestre qui suit est le pic d'avant Noël), alors que la valeur vient d'un trimestre creux (juin à août) : une autre saison donnerait d'autres chiffres.

## D-021 — Valeur d'un client retenu : CA net des 90 jours, annulations « Manual » comprises (choix de Martin, problème trouvé sur le test)

- **Décision.**
  - **Nouvelle définition.** La valeur d'un client retenu dans la courbe de gain (D-020) devient son **CA net des 90 jours avant la coupure** : ventes de produits, moins les annulations de produits, moins les lignes d'annulation « Manual » (code `M` sur une facture `C`), le tout daté dans la même fenêtre. Une valeur négative est ramenée à 0.
  - **Où elle est calculée.** Dans dbt :
    - `stg_manual_cancellations` isole les lignes « Manual », avec la même règle de copies exactes que `stg_transactions` ;
    - `customer_value` calcule la valeur par (client, coupure) ;
    - `churn_dataset` la porte dans la colonne `net_sales_90d`.
  - **Ce n'est pas une feature.** La colonne n'est pas dans la liste blanche et figure dans `NOT_FEATURES`. Le modèle, ses features et les chiffres de l'étape 5 ne changent pas.
- **Comment on l'a trouvé.** C'est la relecture anti-fuite de l'étape 6, en regardant **le test**.
  - Le client 15098 commande 60 paniers à 649,50 £ (38 970 £) le 2011-06-10, puis une ligne « Manual » annule ce montant trois minutes plus tard.
  - Le nettoyage (D-012) retire les lignes `M` comme non-produits, et `sales_90d` est compté avant annulations. La commande restait donc, l'annulation disparaissait. Sa valeur était 39 916,50 £ pour un CA réel de 649,50 £, et il faisait 2 375 £ des 3 304 £ de gain du scénario central.
  - Ampleur : 397 lignes « Manual » d'annulation (229 clients, 337 k£), dont 27 clients au test.
  - Ce n'est pas une fuite : tout se passe avant la coupure. La correction est une règle générale, appliquée de la même façon à toutes les coupures, et non un traitement de ce client ; aucun plafond n'a été fixé d'après le test. Les chiffres de gain publiés ensuite sont donc un second regard sur le test.
- **Alternatives.**
  - Corriger le nettoyage lui-même (les lignes « Manual » d'annulation deviennent des annulations dans les features), avec des montants de features nets. Il faudrait réentraîner, refaire la relecture et regarder le test une troisième fois. Sur la fenêtre de 180 jours des features, 340 lignes d'entraînement sur 21 841 (94 clients, 1,6 %) contiennent une annulation « Manual » ; à reconsidérer plus tard. Fait depuis : c'est D-027.
  - Ne rien changer et documenter.
  - Déduire aussi les remises (code `D`, 13,8 k£ sur 52 clients) et les autres ajustements : hors du choix de Martin, et faible.
- **Pourquoi.** La valeur d'un client doit être ce qu'il a réellement payé : une commande annulée le jour même ne protège aucun chiffre d'affaires. Corriger seulement la valeur règle le chiffre faux de la courbe de gain sans toucher au modèle déjà relu et évalué.
- **Limite assumée.** Les lignes « Manual » de vente (code `M` sur une facture normale : 688 lignes après dédoublonnage, 443 clients) ne sont pas ajoutées à la valeur, alors que les annulations « Manual » en sont retirées. La valeur est donc un peu prudente quand un client a les deux dans la fenêtre : au test, 4 clients, 646 £ au plus.

## D-022 — Couche LLM : le code décide qui contacter, le LLM choisit l'action permise et rédige la fiche

- **Décision.**
  - **Qui contacter, et par quel canal.** C'est le code qui le décide, avec la règle du gain espéré (D-020, scénario central) :
    - un appel n'est permis que si son gain espéré est positif ;
    - sinon, un e-mail est permis si la probabilité calibrée atteint le seuil figé en D-017 (0,37) ;
    - sinon, aucune action, et le LLM n'est pas appelé.
  - **Catalogue fermé, sans aucune remise** (cohérent avec l'appel seul choisi en D-020) :
    - `reactivation_call` : appel à un habitué ;
    - `second_order_call` : appel d'accueil à un client à un seul jour d'achat ;
    - `service_recovery_call` : appel qualité, permis seulement si le client a des annulations ;
    - `reorder_reminder_email` ;
    - `no_action`.
  - **Rôle du LLM.** Il reçoit une fiche de faits : probabilité, valeur nette des 90 jours (D-021), gain espéré d'un appel, nouveau client ou habitué, pays, les 3 facteurs SHAP qui augmentent le risque et les 3 qui le réduisent (D-019, effet de saison à part). Il choisit l'action parmi celles permises et écrit, en anglais, une phrase de synthèse, 1 à 3 raisons qui citent chacune un facteur de la fiche, et 2 ou 3 points à aborder.
  - **Référence.** Une règle simple sert de point de comparaison et de texte de repli : appel qualité si une annulation figure parmi les facteurs de risque, sinon l'appel du segment.
- **Alternatives.** Laisser le LLM décider qui appeler (il dépenserait le budget sans chiffrage) ; une remise volume (option B de D-020, écartée par Martin) ; des textes entièrement fixes, sans LLM.
- **Pourquoi.** La décision qui coûte de l'argent reste calculée, testée et défendable avec les hypothèses de Martin. Le LLM n'intervient que là où il apporte quelque chose : relier les facteurs d'un client à une raison et à une conversation concrète pour le commercial. Le choix d'action n'est réel que pour les clients qui ont deux appels permis (environ un tiers des appels au test) ; pour les autres, la valeur du LLM est dans le texte, et la règle de référence permet de le dire honnêtement.
- **Statut.** Catalogue proposé à Martin, et validé par lui le 2026-11-25 avant la fusion (décision métier).

## D-023 — Fournisseur : Claude via Claude Code et l'abonnement de Martin, réponses versionnées en cache (choix de Martin)

- **Décision.**
  - **Comment le modèle est appelé.** Claude Opus 5.5 (`claude-opus-5-5`, effort `low`) est appelé par la commande `claude -p --json-schema` de Claude Code, en mode script, avec l'abonnement de Martin, sans clé API. Il n'y a ni outil, ni serveur MCP, ni session enregistrée, ni réglage utilisateur (`--setting-sources=project,local`), et l'appel part d'un dossier temporaire vide.
  - **Ce que le modèle reçoit.** Le prompt système, la fiche du client, et ce que Claude Code ajoute de lui-même : l'adresse e-mail du compte (aucune réponse ne la reprend, c'est vérifié).
  - **Correction après la relecture.** Les premières réponses avaient aussi reçu le `~/.claude/CLAUDE.md` de Martin, une note de trois lignes sur un autre outil, sans rapport avec la tâche. Il est exclu depuis, et toutes les réponses ont été redemandées.
  - **Le cache.** Chaque réponse est enregistrée dans `llm_cache/retention.jsonl`, versionné dans le dépôt. La clé est l'empreinte SHA-256 du modèle, de l'effort, de ce contexte, du prompt système, de la fiche et du schéma : toute modification de l'un d'eux fait redemander la réponse. Les réponses qui ne servent plus sont déplacées dans `llm_cache/stale.jsonl`, pas effacées.
  - **Rejouer sans connexion.** La CI, l'appli en ligne et toute personne qui clone le dépôt rejouent le cache sans connexion ni clé. Un client absent du cache reçoit le texte de repli, marqué comme tel.
  - **Changer de fournisseur** revient à écrire une classe avec une méthode `complete`.
- **Alternatives** (proposées à Martin avec leurs coûts) : Gemini Flash-Lite en offre gratuite ; Claude Haiku 5.5 par l'API, environ 0,30 $ pour l'étape ; un modèle ouvert en local avec Ollama.
- **Pourquoi.**
  - **Le choix.** C'est celui de Martin : il a un abonnement Claude Max dont il veut utiliser les jetons plutôt que de payer une API en plus.
  - **Ce que les conditions permettent.** La documentation de Claude Code réserve la connexion par abonnement à « l'usage ordinaire de Claude Code ». Elle permet explicitement à un utilisateur de se connecter au binaire Claude Code non modifié avec son propre abonnement. Elle interdit en revanche de faire passer par un abonnement les requêtes d'autres utilisateurs. Ici, c'est Martin qui lance le binaire officiel sur sa machine, pour son projet, pour environ 200 réponses. L'appli publique ne fait jamais d'appel : elle lit le cache.
  - **Le modèle.** Opus 5.5 a été choisi avant toute mesure : c'est le modèle le plus capable proposé par défaut, et l'abonnement en couvre le coût. En effort bas, il répond en 5 à 6 secondes. Le contrôle avec Haiku 5.5 du rapport ne sert pas à revenir sur ce choix : comparer des modèles sur le test, ce serait choisir d'après le test (D-017).
  - **Le cache.** Il rend la démo reproductible et gratuite, et il protège contre les changements de modèle.
- **Limites assumées.**
  - Le mode script de Claude Code est pensé pour un développeur, pas pour un service : en production, on passerait par l'API avec une clé et le SDK officiel.
  - La documentation annonce que `--bare` (qui exige une clé API) deviendra le mode par défaut de `-p` : il faudra alors adapter la commande.
  - Les réponses du LLM ne sont pas déterministes : seul le cache garantit qu'on relit les mêmes.

## D-024 — Garde-fous vérifiés en code et petite évaluation sur échantillons fixes

- **Décision.**
  - **Garde-fous, appliqués à chaque réponse, en plus du schéma JSON envoyé au modèle** (dont les listes fermées limitent déjà l'action et les facteurs) :
    - champs et types exacts ;
    - action permise ;
    - facteurs connus et distincts, dont au moins un facteur qui augmente le risque ;
    - pour chaque raison, un sens (`raises risk` ou `lowers risk`) identique à celui de la fiche : un facteur qui réduit le risque peut dire pourquoi le client vaut l'effort, jamais pourquoi il risque de partir ;
    - aucun facteur sans valeur (écart moyen et ratio de retard d'un client à un seul jour d'achat) : il ne ferait que répéter ce statut ;
    - longueurs maximales ;
    - aucune remise ni concession commerciale (liste de motifs : discount, voucher, free shipping, % off…) ;
    - aucun chiffre absent de la fiche, séparateurs de milliers ignorés ; la date de la coupure n'en est pas une source (2011-09-01 ne justifie ni un 9 ni un 1).

    Une réponse rejetée est redemandée une fois avec la liste des problèmes. Si elle est encore rejetée, elle est remplacée par un texte déterministe construit à partir des faits ; un test vérifie que ce texte passe lui-même tous les garde-fous.
  - **Évaluation** (`uv run python -m churn.llm_eval`, rapport `docs/llm_evaluation.md`), sur des échantillons tirés avec une graine fixe :
    - **mise au point** : 16 clients de la coupure de validation, seuls regardés pendant l'écriture du prompt. Trois versions du prompt : la v1 passait tous les contrôles, mais le sens de chaque facteur n'était vérifié qu'à la main ; la v2 ajoute le champ `effect`, vérifié en code ; la v3 interdit de citer un facteur sans valeur, après quatre réponses sur 16 qui le faisaient ;
    - **évaluation** : 50 clients de la coupure de test, autant par type de fiche (appel nouveau client, appel habitué, appel avec annulations, e-mail). Les appels sont donc volontairement surreprésentés : 87 % des clients du test qui passent par le LLM reçoivent un e-mail. Ils sont répondus avec le prompt figé ;
    - **contrôle** : les mêmes 50 clients du test, passés à un modèle plus petit (Claude Haiku 5.5). Il a été ajouté après la lecture du premier passage, parce qu'aucun garde-fou ne s'était déclenché. Il sert à voir si les garde-fous réagissent sur de vraies réponses et ne choisit rien, pas même le modèle ;
    - **démo** : les 150 clients de la coupure de score au plus fort gain espéré d'un appel (100 appels, 50 e-mails).
  - **Mesures** : réponses acceptées du premier coup, après la relance ou remplacées ; règles enfreintes au premier essai, avec une borne supérieure à 95 % quand on n'en voit aucune ; accord avec la règle de référence quand deux appels sont permis ; jetons et durée. La qualité des textes passe par une grille de relecture humaine de 10 réponses, à remplir par Martin.
  - **Protocole garanti par le code** (après la relecture anti-fuite) :
    - `--live` ne demande à Claude que l'échantillon de mise au point ;
    - il faut `--final` pour le test, le contrôle et la démo ;
    - chaque passage final est consigné dans `llm_cache/eval_runs.json` (date, commit, prompt, contexte, résultats) ;
    - un prompt différent de celui du premier passage sur le test est refusé sans `--second-look`.
- **Alternatives.** Un LLM juge (un second modèle qui note le premier : coût, et un biais difficile à mesurer) ; l'évaluation directement sur le test (on réglerait le prompt sur les chiffres publiés) ; aucun garde-fou (on ferait confiance au modèle).
- **Pourquoi.** Les erreurs graves d'un texte commercial sont vérifiables en code : une remise non prévue, un chiffre inventé, une action hors budget. On les bloque donc avant qu'un commercial ne les lise. Mettre au point sur la validation et mesurer sur le test reprend la discipline de l'étape 5, même si aucun label n'est utilisé : l'évaluation ne mesure pas le churn, seulement le respect des règles.
- **Résultat** (passage retenu, voir `llm_cache/eval_runs.json`) :
  - **Test.** 48 des 50 premières réponses passent toutes les règles. Les 2 autres avaient une phrase de synthèse de plus de 25 mots, et la relance a corrigé les deux. Le taux de premières réponses à reprendre vaut donc 4 %, avec un intervalle exact à 95 % de 0,5 % à 13,7 %.
  - **Contrôle** (Haiku 5.5) : 1 sur 50, même règle. **Démo** : 1 sur 150, même règle.
  - **Aucune autre règle enfreinte** : aucune remise, aucun chiffre inventé, aucun facteur ou sens faux. Aucun client ne finit avec le texte de repli.
  - **Le choix entre deux appels** rejoint la règle de référence 11 fois sur 12 au test ; le seul écart est listé dans le rapport.
  - **Les règles jamais enfreintes** sont faciles à suivre quand le schéma ferme l'action et les facteurs. Leur détection est démontrée par les tests, avec des réponses fabriquées.
- **Relecture anti-fuite (agent `leakage-reviewer`, 2026-11-25).** Elle n'a trouvé aucune fuite : ni label ni donnée postérieure à la coupure dans la fiche (prompts identiques une fois le label retiré), aucun réglage sur le test, étapes 5 et 6 inchangées. Elle a relevé deux problèmes de protocole et quatre remarques, tous corrigés :
  - **Contrôle Haiku.** Il a été ajouté après la lecture du test, et D-023 en tirait une conclusion sur le choix du modèle. Cette conclusion est retirée, et le contrôle ne choisit rien.
  - **Séparation entre mise au point et test.** Elle ne tenait qu'à une habitude : un `--live` interrogeait tous les échantillons. Elle est désormais garantie par le code.
  - **Réponses effacées.** Les réponses v1 et v2 de la mise au point avaient été effacées par le nettoyage du cache. Elles ne sont pas récupérables ; le récit des trois versions ci-dessus repose sur les notes de la session. Depuis, rien n'est plus effacé.
  - **Contrôle des chiffres.** Il acceptait les chiffres de la date de coupure ; ce n'est plus le cas.
  - **Incertitude.** Les comptes sont donnés avec un intervalle.
  - **Label.** Il est retiré par le code avant de construire les fiches.
  - **Contexte du modèle.** Le mode script chargeait le `~/.claude/CLAUDE.md` de Martin (D-023). Il est exclu, et toutes les réponses ont été redemandées avec le même prompt v3. **Le test a donc été répondu deux fois avec le même prompt.** Les deux passages sont consignés, et les réponses du premier sont dans `llm_cache/stale.jsonl`. Le premier passage n'avait aucune réponse à reprendre, le second en a eu 2 : c'est la variabilité d'un passage à l'autre.
- **Limites assumées.**
  - Seuls les chiffres écrits en chiffres sont contrôlés.
  - Le contrôle vérifie qu'un chiffre figure dans la fiche, pas qu'il est rattaché au bon fait (un « 30 » peut venir de « derniers 30 jours »).
  - Un fait inventé sans chiffre n'est vu que par la relecture humaine.
  - Le cache ne couvre que ces échantillons.
  - L'effet réel d'une action sur la rétention n'est pas mesuré : il faudrait un groupe témoin.

## D-025 — Service : scores par lot servis par une API FastAPI et une appli Streamlit, image Docker légère

- **Décision.**
  - **Scoring par lot.** `uv run python -m churn.score` applique le modèle figé à la coupure de score (2011-12-10 : 2 885 clients actifs, sans label). Il écrit `app_data/scores.parquet` (218 Ko, versionné), qui contient pour chaque client :
    - la probabilité, la valeur nette et le gain espéré d'un appel ;
    - les actions permises ;
    - les facteurs SHAP, avec leur contribution pour le graphique ;
    - la fiche d'action : réponse de Claude tirée du cache pour les 150 clients prioritaires, texte modèle pour les autres, règle pour les 507 clients à faible risque.

    Ce module n'appelle jamais le LLM.
  - **API FastAPI** (`churn.api`) :
    - `/health` et `/summary` ;
    - `/customers` : ordre de priorité, filtre par action, pagination ;
    - `/customers/{id}` : 404 si le client n'est pas actif.

    Des schémas pydantic documentent les réponses sur `/docs`.
  - **Appli Streamlit** (`app/streamlit_app.py`) : indicateurs, avertissement sur l'effet décembre, liste de priorité filtrable, fiche client avec graphique SHAP, raisons, points à aborder et origine du texte (Claude, modèle ou règle).
  - **Dépendances.**
    - Un groupe `app` (fastapi, uvicorn, streamlit, pyarrow). `uv sync` installe toujours tout, car les groupes par défaut sont `dev` et `app`.
    - `app/requirements.txt` est exporté de `uv.lock`, avec les versions exactes et les empreintes. La CI vérifie qu'il correspond au lock.
  - **Image Docker.**
    - Base `python:3.12.16-slim-trixie` figée par empreinte.
    - Installation du seul groupe `app` avec `pip --require-hashes`.
    - Copie des quatre modules de service, du fichier de scores et de l'appli. `.dockerignore` en liste blanche.
    - Utilisateur non root.
    - Démarre l'appli par défaut (port 8501), ou l'API avec `uvicorn churn.api:app` (port 8000).
    - Taille mesurée en CI : 188 Mo compressés, 816 Mo sur disque.
  - **CI.**
    - Nouveau job `docker` : il construit l'image, démarre l'API et l'appli, attend qu'elles répondent, puis interroge l'API (liste, fiche, 404).
    - Le job de tests lance aussi l'appli avec `streamlit.testing` et vérifie que le code de service n'importe pas la pile d'entraînement.
- **Alternatives.**
  - Un scoring en direct dans l'API : il faudrait LightGBM et SHAP dans l'image, et des features qu'on ne calcule que dans l'entrepôt.
  - Une appli qui appelle l'API : deux services à héberger pour la démo.
  - Une image avec toutes les dépendances : dbt et MLflow ne servent à rien au service.
  - Du JSON au lieu de Parquet : 4,6 Mo contre 218 Ko, parce que les textes modèles se répètent.
- **Pourquoi.**
  - Le churn se décide une fois par trimestre. Des scores calculés par lot et servis tels quels, c'est le schéma le plus simple à vérifier, et la même table alimente l'API, l'appli et l'image.
  - Séparer les dépendances garde l'image petite et prouve, test à l'appui, que le service ne dépend pas de l'entraînement.
  - Copier explicitement les fichiers de service fait échouer la CI quand un import manque, au lieu de le découvrir en ligne.
- **Correction (2026-11-28).** `load_scores` gardait en mémoire le premier fichier lu. Après la fusion de l'option B, Streamlit a bien récupéré le nouveau `scores.parquet`, mais l'appli en ligne a continué de servir l'ancien jusqu'à un redémarrage manuel. Le cache dépend désormais de la date de modification et de la taille du fichier : une nouvelle version est relue sans redémarrage. Un test le vérifie, et il échoue avec l'ancien code.
- **Limites assumées.**
  - Les scores sont figés au 2011-12-10. Un nouveau trimestre demande de relancer ingest, transform et score, puis le LLM pour les nouveaux clients prioritaires.
  - L'effet décembre (probabilité moyenne de 58 %, 935 appels rentables) vient de l'unique décembre vu à l'entraînement. L'appli l'affiche.
- **Hébergement.** Voir D-026.

## D-026 — Démo en ligne : Streamlit Community Cloud, déployée quand le dépôt devient public (choix de Martin)

- **Décision.**
  - **Où et comment.** L'appli est hébergée sur Streamlit Community Cloud, depuis la branche `main`, une fois le dépôt public. Fichier d'entrée `app/streamlit_app.py`, Python 3.12, adresse prévue `churn-retention-mbolmier.streamlit.app`.
  - **Dépendances.** Community Cloud prend d'abord le fichier de dépendances du dossier de l'appli, donc `app/requirements.txt`, avant `uv.lock`. Ce sont les versions exactes, avec leurs empreintes, de l'image Docker, sans la pile d'entraînement.
  - **Code.** L'appli importe `churn.serving` directement depuis `src/`, sans installer le paquet.
  - **Ni clé ni LLM.** L'appli lit `app_data/scores.parquet` ; il n'y a ni clé, ni appel au LLM.
  - **Vérification.** Dans un environnement Python 3.12 neuf, avec le seul `app/requirements.txt` installé en vérifiant les empreintes et le paquet `churn` non installé, l'appli s'affiche entièrement (`streamlit.testing`).
- **Visibilité : pas de phase privée (choix de Martin, 2026-11-25).**
  - **Ce que demande un dépôt privé.** Pour lire un dépôt privé, Streamlit demande à GitHub le droit `repo` : lire et écrire tous les dépôts publics et privés du compte (code, issues, PR, réglages, webhooks, clés de déploiement), avec en plus la gestion des ressources de ses organisations. Ce constat a été fait sur l'écran d'autorisation de GitHub, à la première tentative de déploiement.
  - **Ce que Martin a choisi.** Il a refusé ce droit, trop large pour une démo, et l'autorisation a été annulée. L'appli sera déployée quand le dépôt deviendra public (étape 9, avec son accord), avec le seul accès aux dépôts publics que Streamlit a déjà. Elle sera donc publique en même temps que le dépôt.
  - **Ce qui sera public.** Les scores, les facteurs SHAP et les fiches d'action de la coupure 2011-12-10. Ce sont des données dérivées des données publiques UCI (CC BY 4.0), avec les identifiants clients anonymes du jeu, sans aucune donnée personnelle.
- **Déploiement (2026-11-28).**
  - **Mise en ligne.** Le dépôt est passé en public avec l'accord de Martin. L'appli tourne sur https://churn-retention-mbolmier.streamlit.app, depuis `main`.
  - **Dépendances utilisées.** Le journal confirme une installation par uv depuis `app/requirements.txt` (40 paquets, ni LightGBM ni MLflow), en Python 3.12.16. Il signale aussi la présence de `uv.lock` et de `pyproject.toml`, qui n'ont pas servi.
  - **Version de Python.** Le formulaire proposait Python 3.14 par défaut, et non 3.12 comme l'annonçait la documentation : la version a été choisie à la main.
  - **Seul écart avec le lock.** Community Cloud remplace d'office `pyarrow` 26.0.1 par la 24.0.0, à cause d'un plantage connu (apache/arrow#50471). Vérifié en ligne : le fichier de scores se lit et l'appli affiche les mêmes chiffres qu'en local.
  - **Accès.** Un visiteur anonyme arrive sur l'appli, sans écran de connexion.
  - **Mises à jour.** Un push sur `main` met à jour les fichiers de l'appli en ligne sans redémarrer son processus. Les données sont relues grâce à la correction de D-025. En revanche, Streamlit ne surveille que le dossier de l'appli : une modification de `src/` peut demander un redémarrage, depuis « Manage app » puis « Reboot app ».
- **Alternatives.**
  - Hugging Face Spaces avec notre image Docker : payant depuis 2026, car les Spaces Docker exigent l'abonnement PRO.
  - Un autre hébergeur Docker (Render par exemple) : non évalué.
- **Pourquoi.**
  - C'est gratuit et lié au dépôt GitHub : chaque push sur `main` redéploie l'appli.
  - Community Cloud lit nos dépendances verrouillées.
  - Contrepartie : ce n'est pas l'image Docker qui tourne en ligne, mais les mêmes versions exactes. L'image reste construite et testée en CI.
- **Limites assumées.**
  - L'appli se met en veille après 12 heures sans visite ; un clic suffit à la réveiller.
  - Elle est hébergée aux États-Unis.
  - La documentation ne dit pas si l'on peut changer la branche d'une appli déployée : d'où le déploiement depuis `main` plutôt que depuis une branche d'étape.

## D-027 — Option B : les annulations « Manual » deviennent des annulations dans les features (choix de Martin), test lu une troisième fois

- **Décision.**
  - **Ce qui change.** Les lignes d'annulation « Manual » (code `M` sur une facture `C`, isolées par `stg_manual_cancellations`, D-021) entrent dans `customer_features` comme les annulations de produits : à leur propre date, sans être rattachées à la facture d'origine. Elles comptent dans le montant annulé (`cancelled_amount_180d`), donc dans le taux d'annulation (`cancellation_rate_180d`). Elles comptent aussi dans le nombre de factures annulées (`n_cancelled_invoices_180d`) : c'est le choix de Martin. Une facture qui mêle des annulations de produits et une ligne « Manual » compte une seule fois.
  - **Ce qui ne change pas.**
    - Les ventes restent brutes (`sales_90d`, `sales_180d`, panier moyen), comme pour les annulations de produits. Récence, ancienneté, jours d'achat, factures, produits distincts et pays ne lisent que les lignes de produits.
    - Le label et la population ignorent toujours les annulations : un achat reste un achat, même annulé le jour même.
    - La valeur du gain (`net_sales_90d`, D-021) déduisait déjà ces lignes. Les lignes « Manual » de vente (code `M` sur une facture normale) restent écartées, comme en D-021.
    - Restent aussi inchangés la liste des features (D-015), la grille, la règle de sélection, la méthode de calibration et la règle du seuil (D-017), les hypothèses de gain (D-020) et le prompt v3 (D-024). Les valeurs de la calibration et du seuil, elles, sont réajustées sur la validation.
  - **Ampleur.**
    - 397 lignes « Manual » d'annulation, sur 360 factures (229 clients, 337 k£) ; 310 de ces factures n'ont aucune autre ligne.
    - Sur la fenêtre de 180 jours, la correction change 340 lignes d'entraînement sur 21 841 (94 clients, 1,6 %), dont 104 sans autre annulation. Elle change aussi 34 lignes de validation sur 1 957, 43 lignes de test sur 1 919 et 59 lignes de score sur 2 885.
    - Au test, le montant annulé du client 15098 passe de 297 £ à 39 267 £, et son taux d'annulation de 1 % à 98 %.
- **Réentraînement et troisième lecture du test** (écrit avant de lancer `churn.train`).
  - `churn.train` refait toute la procédure de D-017 sur les nouvelles features. Le modèle final est celui que donne la règle fixée d'avance, la meilleure PR-AUC de validation, quel qu'il soit. On n'en change pas d'après le test.
  - Le test (2011-09-01) a déjà été lu deux fois : pour évaluer le modèle (D-017), puis pour les chiffres de gain corrigés (D-021). Ce réentraînement en est la **troisième lecture**. Les chiffres précédents du test restent dans ce journal, pour comparaison.
  - **La validation d'abord.** `churn.train` lit la validation et le test dans la même exécution. La sélection est donc d'abord lancée seule (`select_model`, qui ne reçoit pas le test), et ses résultats sont écrits ci-dessous et commités. Ensuite seulement, `churn.train` refait la même sélection (graines fixes) et lit le test.
  - **L'option B reste, quel que soit le test.** Le problème a été trouvé par une ligne du test : le client 15098 y est parti, puisque seul un client parti rapporte un gain (D-021). La correction change justement cette ligne. Comparer la PR-AUC du test à celle de D-017 pour garder ou annuler l'option B reviendrait à choisir sur le test. L'avant-après se juge sur la validation (PR-AUC de 0,703 en D-017) ; l'écart au test est seulement décrit.
  - La correction reste une règle générale, appliquée de la même façon à toutes les coupures. Elle n'a aucun paramètre, donc rien n'y est réglé d'après le test.
- **Fiches LLM (choix de Martin).**
  - Les probabilités et les facteurs SHAP changent avec le modèle, donc les fiches de faits aussi : presque aucune réponse du cache ne correspond plus.
  - Toutes les réponses sont redemandées à Claude (`churn.llm_eval --live --final`), avec le même modèle, le même contexte et le même prompt v3.
  - C'est le **troisième passage de l'échantillon du test**. Il est consigné dans `llm_cache/eval_runs.json` avec une note, et les anciennes réponses vont dans `stale.jsonl`. Le prompt n'est pas modifié d'après ce passage.
- **Alternatives.**
  - Compter les lignes « Manual » dans les montants seulement (écarté par Martin). 104 lignes d'entraînement auraient alors un montant annulé avec « 0 facture annulée ». Et l'appel qualité (D-022), permis seulement quand ce nombre est positif, leur resterait fermé.
  - Des ventes nettes des annulations. Toutes les lignes qui ont une annulation de produit changeraient, pas seulement ces 340. Et une annulation serait parfois déduite de ventes d'une autre fenêtre, quand la commande d'origine est plus ancienne.
  - Garder les lignes « Manual » dans `stg_transactions`. Elles changeraient les comptes du nettoyage et la règle « produits seulement » (D-012), alors que le modèle dédié existe déjà.
  - Ne rien changer : c'était le statu quo de D-021.
  - Garder les textes modèles au lieu de redemander les réponses (écarté par Martin) : la démo n'afficherait plus aucun texte de Claude.
- **Pourquoi.**
  - Une annulation « Manual » est un avoir comme un autre : la commande est restée dans les ventes, mais le client ne l'a pas payée. Pour une annulation de produit, le modèle voit la vente et l'annulation ; pour une annulation « Manual », il ne voyait que la vente.
  - Traiter les deux de la même façon rend les features cohérentes avec la valeur du gain (D-021) et avec la règle « annulations à leur propre date ».
  - Compter la facture garde la fiche lisible pour le commercial, puisqu'un montant annulé va avec au moins une facture annulée. Cela ouvre aussi l'appel qualité à ces clients.
- **Pourquoi ce n'est pas une fuite.** Les lignes « Manual » rejoignent les lignes de produits avant l'unique jointure, qui filtre `invoice_day < cutoff_date`. Leur dédoublonnage compare des copies exactes, ligne par ligne.
- **Vérifications.**
  - **Jeu synthétique.** Il gagne quatre cas :
    - une commande de 600 £ annulée une heure plus tard par une ligne « Manual » sur sa propre facture, comme pour le client 15098 ;
    - une ligne « Manual » sur la même facture qu'une annulation de produit, datée à minuit le jour d'une coupure ;
    - une ligne « Manual » dans la fenêtre de label de la coupure de test ;
    - une ligne « Manual » de vente, qui doit rester exclue.

    Le test « voyage dans le temps » tourne aussi à la coupure de test.
  - **Deux nouveaux tests dbt**, qui tournent aussi sur les vraies données :
    - les features voient toutes les annulations que la valeur déduit (sur les anciennes features, ce test signale 205 lignes client × coupure) ;
    - les trois features d'annulation sont égales à un recomptage indépendant, borné explicitement à `[coupure − 180 jours ; coupure)`. Ce test-là borne les features par le haut : une fuite ne peut que les gonfler.
  - **Fuites volontaires.**
    - Lignes « Manual » qui échappent au filtre de date : le recomptage échoue sur 755 lignes réelles (essai sur une copie de l'entrepôt). Sur le jeu synthétique, le test « voyage dans le temps » échoue aux trois coupures, même sans le recomptage.
    - Lignes « Manual » du jour de la coupure : le recomptage échoue, et le test « voyage dans le temps » aussi.
    - Lignes « Manual » retirées du nombre de factures (l'option écartée par Martin) : le premier nouveau test échoue.
  - **Données réelles.**
    - `dbt build` passe ses 39 tests.
    - Entre l'ancienne et la nouvelle table, seules les trois features d'annulation changent : sur 340 lignes d'entraînement, 34 de validation, 43 de test et 59 de score.
    - Les ventes bougent d'au plus 7 × 10⁻¹¹ £, parce que DuckDB additionne en parallèle, dans un ordre qui varie d'une construction à l'autre.
    - Le taux d'annulation dépasse 1 sur 47 lignes au lieu de 16 : un avoir « Manual » peut porter sur une commande plus ancienne que la fenêtre. Il monte jusqu'à 14,3 pour le client 17017.
- **Relecture anti-fuite (agent `leakage-reviewer`, 2026-11-28).**
  - **Verdict.** Elle ne trouve aucune fuite. Elle a recalculé les trois features depuis la table brute, et les 28 602 lignes concordent. Elle a vérifié que les avoirs « Manual » portent leur vraie date, puisque les numéros de facture croissent avec le temps, et que leur dédoublonnage tient. Elle n'a calculé aucune statistique sur le label du test.
  - **Ses remarques, toutes traitées avant le réentraînement :**
    - `churn.train` lit la validation et le test en une seule fois : la sélection est donc lancée seule d'abord (voir plus haut) ;
    - le problème a été trouvé par une ligne du test : d'où la phrase « l'option B reste, quel que soit le test » ;
    - il manquait une borne haute sur les vraies données : c'est le test de recomptage ;
    - il fallait prouver que le test « voyage dans le temps » attrape une fuite des lignes « Manual » : c'est fait, et une ligne « Manual » dans la fenêtre de label de la coupure de test le rend utile aussi à cette coupure ;
    - pour le LLM, le passage final reçoit une note (`--note`), et `churn.score` tourne après lui.
- **Résultat sur la validation** (écrit et commité avant de lire le test ; sélection lancée seule, sans le test).
  - **Les candidats.** Les 20 se tiennent toujours en 0,01 de PR-AUC, de 0,692 à 0,701.
  - **Le modèle final**, selon la règle fixée d'avance, est le LightGBM avec `cutoff_month`, `num_leaves` = 31, `min_child_samples` = 20 (249 arbres) : PR-AUC de validation 0,701, log loss 0,552. Avant l'option B, c'était `num_leaves` = 15, `min_child_samples` = 100 (308 arbres), avec 0,703 et 0,551.
  - **Les références.**
    - Meilleur LightGBM sans le mois : 0,699 (avant : 0,701).
    - Meilleure logistique : 0,695 (`C` = 0,01, sans le mois ; avant : 0,699).
    - Règle RFM : 0,672, inchangée, puisqu'elle ne lit pas les annulations.
  - **Calibration et seuil.** Platt : a = 1,068, b = 0,148 (avant : 1,081 et 0,151). Seuil F1 : 0,351 (avant : 0,370). C'est ce seuil figé qui ouvre désormais l'e-mail de relance (D-022).
  - **Lecture.** Sur la validation, l'option B ne gagne rien : le modèle final perd 0,002 de PR-AUC, de l'ordre du bruit sur 1 957 lignes. Elle reste pour la raison donnée plus haut : des features justes, cohérentes avec la valeur du gain. Le réglage retenu change, mais les candidats sont si proches que leur ordre relève du bruit.
- **Résultat sur le test, et ce qu'on n'en fait pas** (troisième lecture, après le commit de la validation).
  - **`churn.train` refait la même sélection** que le passage sur la validation seule : même modèle, mêmes 249 arbres, même calibration et même seuil.
  - **Les chiffres.**
    - Le modèle final fait 0,561 de PR-AUC (0,554 en D-017), la logistique 0,543 (0,545) et la règle RFM 0,506 (inchangée).
    - Le modèle final a une ROC-AUC de 0,756, une précision de 63,0 % sur les 10 % les plus à risque et un score de Brier de 0,180. Il prédit 33,0 % de départs pour 31,9 % observés.
  - **Les écarts.** Avec la logistique, l'écart est de +0,018, avec un intervalle bootstrap à 95 % de [−0,001 ; +0,035] : il n'est toujours pas démontrable. Avec la règle RFM, il est de +0,055 [+0,021 ; +0,087].
  - **Ce qu'on n'en fait pas.**
    - Le test gagne 0,007 quand la validation perd 0,002 : ce sont deux écarts de l'ordre du bruit, et aucun ne décide de l'option B.
    - Le LightGBM sans le mois fait 0,559 : on ne change pas de modèle.
  - **Le client 15098.** Il devient l'exemple « client à un seul jour d'achat le plus à risque » de `docs/explanations.md`, choisi par le code (92,8 %, porté par son taux d'annulation de 98 %). C'est l'effet attendu de la correction sur la ligne même qui l'a fait trouver. Cela ne prouve rien de plus.
  - **Le gain (scénario central).** 113 clients appelés (5,9 %), pour un gain net de 1 031 £ par trimestre (117 et 920 £ avant), ou 759 £ sans le meilleur client. Prudent : −108 £ (−78 £ avant) ; optimiste : 15 341 £ (15 105 £ avant). Classer par probabilité seule rapporte au mieux 19 £, avec un seul appel, et perd de l'argent dès le troisième.
- **Fiches LLM : résultat du troisième passage** (consigné dans `llm_cache/eval_runs.json`).
  - **Réponses.** 267 réponses sont redemandées à Claude. Une seule fiche est restée identique au caractère près : celle du client 14482, dans l'échantillon de mise au point (probabilité arrondie au pour cent, mêmes facteurs). Sa réponse est reprise du cache, comme le veut la clé. Les 269 autres anciennes réponses sont dans `stale.jsonl`.
  - **Test.** 48 des 50 premières réponses passent toutes les règles. Les 2 autres (clients 14257 et 15582) avaient une phrase de synthèse de plus de 25 mots, et la relance les a corrigées. Le taux de premières réponses à reprendre reste de 4 %, avec un intervalle exact à 95 % de 0,5 % à 13,7 %. Le choix entre deux appels rejoint la règle de référence 12 fois sur 12 (11 sur 12 au passage précédent).
  - **Contrôle et démo.** Le contrôle (Haiku 5.5) n'a aucune réponse à reprendre sur 50, la démo aucune sur 150. Aucun client ne finit avec le texte de repli.
  - **Ce que ce passage ne règle pas.** Le prompt reste le v3, et aucune réponse n'a été choisie entre deux passages.
- **Scores de la démo** (coupure 2011-12-10, 2 885 clients actifs).
  - 932 appels rentables (935 avant), dont 66 appels qualité (57 avant) ; 1 479 e-mails (1 443) ; 474 clients sans action (507).
  - La probabilité moyenne reste de 58 % : c'est l'effet décembre (D-025).
  - Les 150 clients prioritaires ont une fiche rédigée par Claude.
  - Les captures de l'appli du README ont été refaites.
  - **Correction du service.** `churn.score` arrondissait le gain espéré d'un appel au centime. Celui du client 17966 (0,0035 £, appel permis) devenait donc 0,00 £, et un test de l'appli l'a signalé. Le gain est désormais stocké sans arrondi, et l'appli l'affiche toujours au centime. Un test unitaire couvre ce cas.
