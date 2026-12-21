# Méthodologie Data Science

## Problème métier

Identifier les clients susceptibles de résilier leur abonnement afin d'aider une équipe
commerciale à prioriser ses actions de fidélisation.

## Variables

- `tenure_months` : ancienneté en mois.
- `monthly_spend` : dépense mensuelle simulée.
- `support_tickets` : nombre de tickets support simulé.
- `contract_type` : type de contrat.
- `payment_method` : moyen de paiement.
- `satisfaction_score` : score de satisfaction simulé.
- `late_payment` : indicateur de retard de paiement.
- `churn` : cible binaire simulée.

## Prétraitement

Les variables numériques sont imputées par la médiane et standardisées.
Les variables catégorielles sont imputées par la modalité la plus fréquente et encodées
avec OneHotEncoder. Le prétraitement est intégré au pipeline Scikit-learn pour limiter
les fuites de données entre entraînement et test.

## Modèle et évaluation

Random Forest avec pondération des classes. Séparation stratifiée 75/25.
Mesures présentées : ROC-AUC et F1-score. Le seuil 0,5 est un choix de démonstration ;
un projet métier doit sélectionner un seuil selon les coûts opérationnels.

## Segmentation

K-Means avec 4 groupes sur les variables de comportement. Les noms de segments sont
attribués selon le niveau moyen de dépense ; ils restent descriptifs et exploratoires.
