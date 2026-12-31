# Prédire le risque de faillite

[![tests](https://github.com/Aya04LA/finacial_anomaly_detection/actions/workflows/tests.yml/badge.svg)](https://github.com/Aya04LA/finacial_anomaly_detection/actions/workflows/tests.yml)

Un modèle simple étudie 12 ratios financiers d'une entreprise et dit s'il faut regarder de plus près. **Il montre
aussi pourquoi.** Projet étudiant, sur 6 819 lignes d'entreprises taïwanaises, dont 220 faillites.

![Une entreprise avec alerte, et les ratios qui expliquent le score](docs/capture.png)

## Est-ce que ça marche ?

Sur 1 364 entreprises que le modèle n'a jamais vues :

| | Résultat | Intervalle à 95 % |
|---|---|---|
| Faillites repérées | **37 sur 44** | 73 à 94 % |
| Entreprises saines accusées à tort | **147 sur 1 320** | |
| Alertes justifiées | 37 sur 184 | 15 à 26 % |

Il repère donc la plupart des faillites, mais **environ 4 alertes sur 5 sont fausses**. Il peut aider à choisir quels
dossiers relire. Il ne doit jamais décider seul d'un crédit.

### Les modèles comparés

| Modèle | AUC (validation) | Précision moyenne (validation) | Faillites repérées sur 44 | Fausses alertes | AUC (test) | Précision moyenne (test) |
|---|---|---|---|---|---|---|
| Régression, peu de ratios **(choisi)** | 0,93 | 0,37 | 37 | 147 | 0,93 | 0,44 |
| Régression, plus de ratios | 0,93 | 0,40 | 35 | 122 | 0,95 | 0,47 |
| Forêt aléatoire | 0,94 | 0,40 | 35 | 96 | 0,95 | 0,51 |
| Gradient Boosting et SMOTE | 0,93 | 0,40 | 33 | 118 | 0,94 | 0,47 |
| Gradient Boosting par histogrammes | 0,93 | 0,46 | 37 | 127 | 0,95 | 0,44 |

Les écarts sont petits. Le modèle choisi classe un peu moins bien que les autres. Nous le gardons parce que son
score est une simple somme : l'effet de chaque ratio se lit directement, sans approximation.

## Lancer

Python 3.12.

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Refaire les mesures et les tests :

```bash
pip install -r requirements-dev.txt
python evaluer.py
python -m pytest -q
```

## Comment ça marche

1. 80 % des entreprises servent à apprendre. Les 20 % restantes ne servent qu'à la mesure finale.
2. Chaque ratio devient un **rang** parmi les entreprises d'entraînement. Certaines colonnes mélangent des valeurs entre
   0 et 1 et des valeurs de plusieurs milliards : le rang y résiste, pas la moyenne.
3. Une régression logistique (L1) garde 12 ratios sur 95. Elle donne plus de poids aux faillites, qui sont rares.
4. Le seuil d'alerte est celui qui repère 80 % des faillites en validation croisée, sur l'entraînement seulement.

| Fichier | Rôle |
|---|---|
| `faillite/modele.py` | les données, le modèle, l'explication d'un score |
| `evaluer.py` | compare les modèles et écrit `models/resultats.json` |
| `app/streamlit_app.py` | l'application |
| `report.md` | le rapport |
| `notebooks/`, `report/rapport.odt` | la première version du travail, gardée telle quelle (voir ci-dessous) |

## Ce que nous avons corrigé

La première version, dans les notebooks et `report/rapport.odt`, contient des erreurs :

- **L'application ne repérait aucune faillite** sur les données d'origine : elle oubliait la préparation faite pendant
  l'entraînement. Un test compare maintenant l'application aux résultats annoncés.
- **La régression logistique n'est pas « trop simple ».** Son AUC de 0,29 venait d'une colonne avec des valeurs de plusieurs
  milliards. Bien préparée, elle atteint 0,93. L'ACP avait le même problème.
- **Le rapport annonçait des explications SHAP** qui n'existaient pas. Les explications actuelles viennent du modèle lui-même.
- Le meilleur modèle était choisi sur le jeu de test. Il l'est maintenant sur l'entraînement.

SMOTE était bien appliqué après la séparation des données. L'appliquer avant donne des scores proches de 1, mais faux.

## Limites

- Des entreprises taïwanaises de 1999 à 2009 : rien ne dit que le modèle marche ailleurs ou aujourd'hui.
- Le jeu de test ne contient que 44 faillites, d'où les larges intervalles. Il avait déjà servi pour la première version.
- Le fichier ne donne ni nom ni année. Une même entreprise pourrait être des deux côtés de la séparation.
- Beaucoup de ratios sont ramenés entre 0 et 1 : on ne peut pas saisir les comptes d'une vraie entreprise.
- Le score classe les entreprises. Ce n'est pas une probabilité de faillite, et il ne prouve aucune cause.

## Données

*Taiwanese Bankruptcy Prediction* (2020), UCI Machine Learning Repository, <https://doi.org/10.24432/C5004D>,
licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.fr). Collecte : Taiwan Economic Journal.
Fichier non modifié, renommé `data/taiwanese_bankruptcy.csv`.
