# Architecture technique

## Flux de données

1. `generate_data()` crée des profils clients synthétiques.
2. `ensure_data()` sauvegarde les données en CSV et dans SQLite (`customers`).
3. Streamlit lit la table SQLite pour les analyses.
4. `feature_pipeline()` impute les valeurs manquantes, standardise les variables numériques,
   encode les variables catégorielles et entraîne un Random Forest.
5. Le modèle calcule une probabilité de churn par client.
6. K-Means segmente les clients à partir de variables comportementales.
7. L'assistant répond via des statistiques locales ou un LLM facultatif.

## Choix techniques

- **Pandas / NumPy** : préparation et analyse des données.
- **SQLite** : persistance SQL simple, sans serveur externe.
- **Scikit-learn** : pipeline reproductible et modèle de classification.
- **Plotly / Streamlit** : visualisation et interface interactive.
- **OpenAI API facultative** : génération de synthèses à partir d'indicateurs agrégés.

## Sécurité

La clé API est lue depuis l'environnement. Aucun secret ne doit être écrit dans le code
ou commité dans le dépôt. Le projet de démonstration ne contient aucune donnée personnelle réelle.
