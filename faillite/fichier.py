"""Lire un fichier CSV envoyé par un visiteur."""
import csv
import io

import numpy as np
import pandas as pd

LIGNES_MAX = 20_000


def lire_csv(octets):
    """Le tableau, quel que soit le séparateur ou l'encodage. ValueError avec une phrase claire sinon."""
    for encodage in ("utf-8-sig", "cp1252"):
        try:
            texte = octets.decode(encodage)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("Fichier illisible. Enregistrez-le en CSV, encodage UTF-8.")
    # Les noms des ratios contiennent des virgules ou des % : on compte sur la ligne d'en-têtes seulement.
    premiere = texte.split("\n", 1)[0]
    separateur = max(";\t,", key=premiere.count)
    try:
        tableau = pd.read_csv(io.StringIO(texte), sep=separateur, decimal="," if separateur == ";" else ".",
                              nrows=LIGNES_MAX + 1)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, csv.Error, ValueError) as e:
        raise ValueError("Fichier illisible. Il faut une ligne d'en-têtes, puis une ligne par entreprise.") from e
    if tableau.empty:
        raise ValueError("Ce fichier ne contient aucune entreprise.")
    if len(tableau) > LIGNES_MAX:
        raise ValueError("Ce fichier est trop long : 20 000 lignes au maximum.")
    tableau.columns = tableau.columns.astype(str).str.strip()
    return tableau


def verifier(tableau, detecteur):
    """(lignes utilisables, nombre de lignes écartées, colonnes hors de l'échelle apprise)."""
    manquantes = [c for c in detecteur.utiles if c not in tableau.columns]
    if manquantes:
        raise ValueError(f"Analyse impossible : il manque {len(manquantes)} des {len(detecteur.utiles)} ratios : "
                         + ", ".join(manquantes) + ".")
    valeurs = tableau[detecteur.utiles].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    bonnes = valeurs.dropna()
    if bonnes.empty:
        raise ValueError("Aucune ligne n'a tous ses ratios remplis avec des nombres.")
    dehors = (bonnes < detecteur.bornes.loc["min"]) | (bonnes > detecteur.bornes.loc["max"])
    return bonnes, len(valeurs) - len(bonnes), [c for c in detecteur.utiles if dehors[c].mean() > 0.05]
