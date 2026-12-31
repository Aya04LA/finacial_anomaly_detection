"""Compare les modèles, choisit le seuil, puis mesure une seule fois sur les entreprises jamais vues.

    python evaluer.py        # environ une minute, réécrit models/resultats.json
"""
import json
import warnings

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline as avec_smote
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import RobustScaler

from faillite.modele import RACINE, Detecteur, charger, nouveau_modele, separer

warnings.filterwarnings("ignore", category=FutureWarning)
RAPPEL_VOULU = 0.80

MODELES = {
    "Régression, peu de ratios": nouveau_modele,
    "Régression, plus de ratios": lambda: nouveau_modele(0.05),
    "Forêt aléatoire": lambda: RandomForestClassifier(
        200, min_samples_leaf=5, class_weight="balanced_subsample", random_state=0, n_jobs=-1),
    "Gradient Boosting et SMOTE": lambda: avec_smote(
        RobustScaler(), SMOTE(random_state=42), GradientBoostingClassifier(max_features="sqrt", random_state=42)),
    "Gradient Boosting par histogrammes": lambda: HistGradientBoostingClassifier(
        class_weight="balanced", learning_rate=0.05, max_iter=150, max_leaf_nodes=8, random_state=0),
}


def seuil_pour(faillite, score, rappel=RAPPEL_VOULU):
    """Le seuil le plus haut qui repère au moins cette part des faillites."""
    faillites = np.sort(np.asarray(score)[np.asarray(faillite) == 1])[::-1]
    return float(faillites[int(np.ceil(rappel * len(faillites))) - 1])


def mesurer(faillite, score, seuil):
    faillite, score = np.asarray(faillite), np.asarray(score)
    alerte = score >= seuil
    return {"faillites_reperees": int((alerte & (faillite == 1)).sum()), "faillites": int(faillite.sum()),
            "fausses_alertes": int((alerte & (faillite == 0)).sum()), "saines": int((faillite == 0).sum()),
            "auc": round(float(roc_auc_score(faillite, score)), 3),
            "precision_moyenne": round(float(average_precision_score(faillite, score)), 3)}


def intervalles(faillite, score, seuil, tirages=2000):
    """Intervalles à 95 % : on retire au hasard, avec remise, les mêmes entreprises."""
    faillite, score, rng = np.asarray(faillite), np.asarray(score), np.random.default_rng(0)
    valeurs = []
    for _ in range(tirages):
        i = rng.integers(0, len(faillite), len(faillite))
        m = mesurer(faillite[i], score[i], seuil)
        valeurs.append([m["auc"], m["precision_moyenne"], m["faillites_reperees"] / m["faillites"],
                        m["faillites_reperees"] / max(m["faillites_reperees"] + m["fausses_alertes"], 1)])
    bas, haut = np.quantile(valeurs, [0.025, 0.975], axis=0).round(3)
    return {n: [float(a), float(b)] for n, a, b in
            zip(("auc", "precision_moyenne", "rappel", "alertes_justifiees"), bas, haut)}


if __name__ == "__main__":
    ratios, faillite = charger()
    x, x_test, y, y_test = separer(ratios, faillite)
    plis = StratifiedKFold(5, shuffle=True, random_state=0)
    comparaison, seuils = {}, {}
    for nom, creer in MODELES.items():
        hors_pli = cross_val_predict(creer(), x, y, cv=plis, method="predict_proba")[:, 1]
        par_pli = np.array([[roc_auc_score(y.iloc[i], hors_pli[i]), average_precision_score(y.iloc[i], hors_pli[i])]
                            for _, i in plis.split(x, y)])
        seuils[nom] = seuil_pour(y, hors_pli)
        final = creer().fit(x, y)
        score = final.predict_proba(x_test)[:, 1]
        comparaison[nom] = {
            "validation_auc": [round(float(par_pli[:, 0].mean()), 3), round(float(par_pli[:, 0].std()), 3)],
            "validation_precision_moyenne": [round(float(par_pli[:, 1].mean()), 3), round(float(par_pli[:, 1].std()), 3)],
            "test": mesurer(y_test, score, seuils[nom])}
        print(nom, json.dumps(comparaison[nom], ensure_ascii=False), flush=True)

    choisi = "Régression, peu de ratios"
    detecteur = Detecteur(x, y, round(seuils[choisi], 4))
    score = detecteur.score(x_test)
    resultats = {"modele": choisi, "seuil": detecteur.seuil, "ratios": detecteur.utiles,
                 "test": mesurer(y_test, score, detecteur.seuil),
                 "intervalles": intervalles(y_test, score, detecteur.seuil), "comparaison": comparaison}
    (RACINE / "models" / "resultats.json").write_text(
        json.dumps(resultats, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: resultats[k] for k in ("seuil", "test", "intervalles")}, ensure_ascii=False))
    print(pd.Series(detecteur.regression.coef_[0], detecteur.colonnes).loc[detecteur.utiles].round(2).to_string())
