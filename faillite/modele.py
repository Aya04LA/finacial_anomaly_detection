"""Les données, le modèle et l'explication de chaque score.

L'application et l'évaluation utilisent ce même fichier : une entreprise est donc
toujours traitée comme pendant l'entraînement.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

RACINE = Path(__file__).resolve().parents[1]
DONNEES = RACINE / "data" / "taiwanese_bankruptcy.csv"
CIBLE = "Bankrupt?"
FORCE = 0.006  # plus c'est petit, moins le modèle garde de ratios (choisi dans evaluer.py)


def charger():
    """(ratios, faillite oui ou non) pour les 6 819 entreprises."""
    tableau = pd.read_csv(DONNEES)
    tableau.columns = tableau.columns.str.strip()
    faillite = tableau.pop(CIBLE)
    return tableau.loc[:, tableau.nunique() > 1].astype(float), faillite


def separer(ratios, faillite):
    """80 % pour apprendre, 20 % jamais vues, avec la même part de faillites."""
    return train_test_split(ratios, faillite, test_size=0.2, stratify=faillite, random_state=42)


def nouveau_modele(force=FORCE):
    """Chaque ratio devient son rang parmi les entreprises (0 = le plus bas, 1 = le plus haut).

    Certaines colonnes mélangent des valeurs entre 0 et 1 et des valeurs de plusieurs
    milliards : le rang est la seule mesure qui y résiste. La régression garde ensuite peu
    de ratios, et chacun ajoute ou retire un nombre de points que l'on peut montrer."""
    return make_pipeline(
        QuantileTransformer(n_quantiles=500, random_state=0),
        StandardScaler(),
        LogisticRegression(penalty="l1", C=force, solver="liblinear", class_weight="balanced", random_state=0),
    )


class Detecteur:
    """Le modèle entraîné, réduit aux ratios qu'il utilise vraiment."""

    def __init__(self, ratios, faillite, seuil):
        self.colonnes = list(ratios.columns)
        self.rangs, self.echelle, self.regression = nouveau_modele().fit(ratios, faillite)
        poids = self.regression.coef_[0]
        self.utiles = [c for c, p in zip(self.colonnes, poids) if p]
        self.seuil = seuil
        self.bornes = ratios[self.utiles].agg(["min", "max"])

    def _parts(self, ratios):
        manquantes = [c for c in self.utiles if c not in ratios.columns]
        if manquantes:
            raise ValueError("Ratios manquants : " + ", ".join(manquantes))
        valeurs = ratios[self.utiles].astype(float)
        if not np.isfinite(valeurs.to_numpy()).all():
            raise ValueError("Des valeurs sont vides ou infinies.")
        # Les autres colonnes ont un poids nul : leur valeur ne change rien.
        complet = pd.DataFrame(0.0, index=ratios.index, columns=self.colonnes)
        complet[self.utiles] = valeurs
        rangs = self.rangs.transform(complet)
        parts = self.echelle.transform(rangs) * self.regression.coef_[0]
        choix = [self.colonnes.index(c) for c in self.utiles]
        return rangs[:, choix], parts[:, choix]

    def score(self, ratios):
        """Score de risque entre 0 et 1. Ce n'est PAS une probabilité de faillite : le modèle
        apprend comme s'il y avait autant de faillites que d'entreprises saines."""
        parts = self._parts(ratios)[1]
        return 1 / (1 + np.exp(-(parts.sum(1) + self.regression.intercept_[0])))

    def expliquer(self, ligne):
        """Pour une entreprise : la valeur, le rang et l'effet de chaque ratio, le plus fort d'abord."""
        rangs, parts = self._parts(ligne)
        tableau = pd.DataFrame({"ratio": self.utiles, "valeur": ligne[self.utiles].iloc[0].to_numpy(float),
                                "rang": rangs[0], "effet": parts[0]})
        return tableau.reindex(tableau.effet.abs().sort_values(ascending=False).index).reset_index(drop=True)
