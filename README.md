# SmartCustomer AI

Plateforme portfolio de Customer Analytics : analyse exploratoire, dashboard BI,
prédiction du churn, segmentation client et assistant conversationnel optionnel.

> **Important :** le jeu de données est synthétique et généré localement. Les métriques
> de modèle sont des résultats expérimentaux sur ces données artificielles ; elles ne
> doivent pas être présentées comme des résultats obtenus en entreprise.

## Fonctionnalités

- Génération d'un jeu de démonstration de 12 000 clients.
- Stockage et lecture SQL via SQLite.
- Dashboard Streamlit avec KPI et visualisations Plotly.
- Pipeline de classification Random Forest avec prétraitement numérique/catégoriel.
- Évaluation avec ROC-AUC et F1-score.
- Scoring individuel du risque de churn et export CSV.
- Segmentation K-Means et profils clients.
- Assistant analytique local ; intégration OpenAI facultative via variable d'environnement.

## Installation

Python 3.10 ou plus récent recommandé.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Au premier lancement, l'application crée `data/customers.csv` et `data/smartcustomer.db`.

## Utilisation

1. Ouvrir **Risque de churn**.
2. Cliquer sur **Entraîner / actualiser le modèle**.
3. Examiner les probabilités et télécharger les scores.
4. Explorer **Segmentation client**.
5. Poser des questions dans **Assistant IA**.

## Activer le LLM (facultatif)

Copier `.env.example` vers `.env`, renseigner `OPENAI_API_KEY`, puis charger
les variables dans l'environnement avant de lancer Streamlit. Ne jamais committer
une clé API dans Git. Sans clé, l'assistant local fonctionne tout de même.

Exemple PowerShell :
```powershell
$env:OPENAI_API_KEY="votre-cle"
streamlit run app.py
```

Exemple macOS/Linux :
```bash
export OPENAI_API_KEY="votre-cle"
streamlit run app.py
```

## Architecture

```text
smartcustomer_ai/
├── app.py                 # Interface Streamlit
├── src/
│   ├── pipeline.py        # Génération, SQLite, ML, segmentation
│   └── assistant.py       # Assistant local + LLM optionnel
├── data/                  # CSV et base SQLite générés au lancement
├── models/                # Modèle entraîné généré à l'exécution
├── docs/
│   ├── ARCHITECTURE.md
│   ├── METHODOLOGIE.md
│   └── PROJECT_PRESENTATION.md
├── requirements.txt
└── .env.example
```

## Limites et pistes d'amélioration

- Données synthétiques : remplacer par un jeu public documenté ou des données anonymisées.
- Ajouter validation croisée, calibration et suivi de dérive.
- Ajuster le seuil de classification selon le coût métier des faux positifs/faux négatifs.
- Ajouter SHAP pour expliquer les prédictions.
- Ajouter tests unitaires, CI/CD et authentification avant tout déploiement.
- Pour un usage réel, vérifier RGPD, sécurité, biais et gouvernance des données.
