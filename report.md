# Rapport : repérer les faillites d'entreprises

Ce rapport remplace la première version (`report/rapport.odt`). Les erreurs corrigées sont listées dans le
[README](README.md#ce-que-nous-avons-corrigé).

## 1. L'idée

Un médecin prend le pouls et la tension avant de s'inquiéter. Ici, les ratios financiers jouent ce rôle : ils ne
remplacent pas l'expert, ils lui disent quels dossiers relire en premier.

## 2. Les données

6 819 lignes et 95 ratios. Seules 220 entreprises (3,23 %) ont fait faillite. Répondre toujours « saine » serait donc
exact à 97 %, et parfaitement inutile. C'est pourquoi nous ne jugeons pas les modèles sur l'exactitude.

Une surprise : dans plusieurs colonnes, la plupart des valeurs sont entre 0 et 1, mais certaines dépassent le milliard.
Couper les 1 % extrêmes ne suffit pas. Une seule colonne de ce type écrasait la première régression (AUC de 0,29)
et la première ACP (une composante expliquait « 100 % » de la variance).

## 3. La préparation

Chaque ratio est remplacé par son rang parmi les entreprises d'entraînement. Tout ce qui s'apprend (rangs, échelle,
choix des ratios, seuil) s'apprend sur ces 80 % de données, jamais sur le jeu de test.

## 4. Les modèles

Cinq modèles sont comparés par validation croisée en 5 parties. Pour les faillites rares, quatre leur donnent plus de poids
et un utilise SMOTE, qui crée des exemples artificiels, seulement dans la partie d'apprentissage.
Les AUC de validation vont de 0,93 à 0,94 : aucun ne se détache nettement. Nous avons gardé la régression à 12 ratios
pour ses explications, en acceptant un classement un peu moins bon.

## 5. Les résultats

Sur 1 364 entreprises jamais vues, dont 44 faillites :

|  | Alerte | Pas d'alerte |
|---|---|---|
| **A fait faillite** | 37 | 7 |
| **N'a pas fait faillite** | 147 | 1173 |

* AUC : 0,93 (intervalle à 95 % : 0,90 à 0,96).
* Précision moyenne : 0,44 (0,30 à 0,59), contre 0,03 au hasard.

Les deux ratios qui pèsent le plus sont le bénéfice par action et les dettes par rapport aux fonds propres.

## 6. Le coût des erreurs

Manquer une faillite peut coûter tout un prêt. Une fausse alerte coûte une relecture. Le seuil cherche donc à repérer 80 %
des faillites, au prix d'environ 4 fausses alertes sur 5. Une banque choisirait ce seuil selon ses propres coûts, que nous
ne connaissons pas.

## 7. Conclusion

La méthode compte plus que le modèle. Bien préparées, les données donnent presque le même résultat avec une régression
lisible qu'avec des modèles plus complexes. La suite utile serait de tester sur d'autres années et d'autres pays.
