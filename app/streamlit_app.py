"""Prédire le risque de faillite : application de démonstration.

    streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from faillite.fichier import lire_csv, verifier  # noqa: E402
from faillite.modele import Detecteur, charger, separer  # noqa: E402
from faillite.pdf import creer_pdf  # noqa: E402
from faillite.textes import RATIOS, nom, nombre, pour_cent  # noqa: E402

RESULTATS = json.loads((RACINE / "models" / "resultats.json").read_text(encoding="utf-8"))
TEST = RESULTATS["test"]
ALERTES = TEST["faillites_reperees"] + TEST["fausses_alertes"]
MONTE, BAISSE = "#c2410c", "#1f5fa8"
LIMITES = (f"Projet étudiant, pas un conseil financier. Sur {nombre(TEST['faillites'] + TEST['saines'])} entreprises jamais "
           f"vues, {TEST['fausses_alertes']} alertes sur {ALERTES} étaient fausses, et "
           f"{TEST['faillites'] - TEST['faillites_reperees']} faillites sur {TEST['faillites']} n'ont pas été repérées. "
           "Le score classe les entreprises : ce n'est pas une probabilité de faillite.")
GRAPHIQUE = {"displayModeBar": False}

st.set_page_config(page_title="Prédire le risque de faillite", page_icon="📉", layout="wide")
st.markdown("""<style>
.block-container { max-width: 1080px; padding-top: 3rem; }
h1 { font-size: clamp(1.7rem, 4vw, 2.6rem) !important; letter-spacing: -.02em; }
.stButton button, .stDownloadButton button { min-height: 44px; }
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Entraînement du modèle, quelques secondes…")
def preparer():
    """Le modèle apprend au démarrage (environ une seconde) : aucun fichier binaire à charger."""
    ratios, faillite = charger()
    x, x_test, y, y_test = separer(ratios, faillite)
    return Detecteur(x, y, RESULTATS["seuil"]), x, y, x_test, y_test


def dessiner_effets(explication):
    e = explication[explication.effet.abs() >= 0.05][::-1]
    figure = go.Figure(go.Bar(
        x=e.effet, y=[f"{nom(r)}<br>rang {100 * g:.0f}" for r, g in zip(e.ratio, e.rang)], orientation="h", marker_color=[MONTE if v > 0 else BAISSE for v in e.effet],
        hovertemplate="%{y} sur 100<extra></extra>"))
    figure.update_layout(height=60 + 46 * len(e), margin=dict(l=0, r=0, t=10, b=10), font_size=14,
                         xaxis=dict(showticklabels=False, showgrid=False, zerolinecolor="#8894a3"),
                         yaxis=dict(automargin=True))
    st.plotly_chart(figure, width="stretch", config=GRAPHIQUE)


def tableau_ratios(explication):
    return pd.DataFrame({
        "Ratio": [nom(r) for r in explication.ratio], "Rang sur 100": (100 * explication.rang).round().astype(int),
        "Effet": ["presque aucun" if abs(v) < 0.05 else "augmente le risque" if v > 0 else "réduit le risque"
                  for v in explication.effet],
        "Ce que c'est": [RATIOS[r][1] for r in explication.ratio]})


def montrer_reponse(score, seuil):
    texte = f"Score de risque : **{100 * score:.0f} sur 100**. Le modèle alerte à partir de {100 * seuil:.0f}."
    if score >= seuil:
        st.error("### Alerte : à vérifier\n" + texte)
    else:
        st.success("### Pas d'alerte du modèle\n" + texte)


detecteur, x, y, x_test, y_test = preparer()
st.title("Prédire le risque de faillite")
st.write(f"Un modèle a étudié {len(detecteur.utiles)} ratios de {nombre(len(x))} entreprises taïwanaises, "
         "de 1999 à 2009. Il essaie de repérer celles qui ont fait faillite.")
essai, resultats, donnees, fichier = st.tabs(["Tester une entreprise", "Est-ce fiable ?", "Les données", "Votre fichier"])

with essai:
    st.write("Voici des entreprises que le modèle n'a **jamais vues**. Choisissez-en une : pourrez-vous faire mieux que lui ?")
    scores = pd.Series(detecteur.score(x_test), x_test.index)
    c1, c2 = st.columns(2)
    groupe = c1.selectbox("Montrer", ["Toutes", "Avec alerte", "Sans alerte"])
    choix = {"Toutes": scores, "Avec alerte": scores[scores >= detecteur.seuil],
             "Sans alerte": scores[scores < detecteur.seuil]}[groupe]
    # Ordre mélangé, toujours le même : la première liste ne donne pas la réponse.
    ordre = choix.sample(frac=1, random_state=4).index
    numero = c2.selectbox("Entreprise", ordre, format_func=lambda i: f"Entreprise n° {i + 1}")
    ligne = x_test.loc[[numero]]
    score = float(scores[numero])
    montrer_reponse(score, detecteur.seuil)
    with st.expander("Voir ce qui s'est vraiment passé"):
        faillite, alerte = bool(y_test[numero]), score >= detecteur.seuil
        st.write(f"**Cette entreprise {'a fait faillite' if faillite else 'n’a pas fait faillite'}.** "
                 + ("Le modèle avait raison." if faillite == alerte else "Le modèle s'est trompé."))
    st.subheader("Pourquoi ce score ?")
    explication = detecteur.expliquer(ligne)
    st.write("**À droite, en orange : augmente le risque.** À gauche, en bleu : le réduit. "
             "Le rang va de 0 (la plus basse des entreprises) à 100 (la plus haute).")
    dessiner_effets(explication)
    with st.expander("Tous les ratios, en mots"):
        st.write("Le rang compare l'entreprise aux autres : 0 est la valeur la plus basse, 100 la plus haute.")
        st.dataframe(tableau_ratios(explication), hide_index=True, width="stretch")
    st.caption("Ces effets décrivent le calcul du modèle. Ils ne prouvent pas la cause d'une faillite.")

    st.subheader("Et si un ratio changeait ?")
    a, b = st.columns([1, 1.4])
    principaux = list(explication.ratio)
    ratio = a.selectbox("Ratio", principaux, format_func=nom, help="Les autres ratios ne bougent pas.")
    rang = int(np.clip(round(100 * explication.set_index("ratio").rang[ratio]), 1, 99))
    nouveau = b.slider("Nouveau rang (1 = très bas, 99 = très haut)", 1, 99, rang, key=f"rang-{numero}-{ratio}")
    if nouveau != rang:
        autre = ligne.copy()
        autre[ratio] = np.quantile(x[ratio], nouveau / 100)
        apres = float(detecteur.score(autre)[0])
        st.write(f"Le score passerait de {100 * score:.0f} à **{100 * apres:.0f} sur 100**"
                 + (", et la réponse changerait." if (apres >= detecteur.seuil) != (score >= detecteur.seuil) else "."))
    else:
        st.write("Déplacez le curseur pour voir le nouveau score.")
    st.warning(LIMITES)
    st.download_button("Télécharger ce résultat en PDF",
                       creer_pdf(f"Entreprise n° {numero + 1} du jeu de test", score, detecteur.seuil, explication, LIMITES),
                       f"faillite-entreprise-{numero + 1}.pdf", "application/pdf")

with resultats:
    st.subheader(f"Sur {nombre(len(x_test))} entreprises jamais vues")
    i = RESULTATS["intervalles"]
    a, b = st.columns(2)
    a.metric("Faillites repérées", f"{TEST['faillites_reperees']} sur {TEST['faillites']}")
    a.write(f"C'est le **rappel**. Avec si peu de faillites, la vraie valeur peut aller de {pour_cent(i['rappel'][0])} "
            f"à {pour_cent(i['rappel'][1])}.")
    b.metric("Alertes justifiées", f"{TEST['faillites_reperees']} sur {ALERTES}")
    b.write(f"C'est la **précision**. Environ {round(5 * TEST['fausses_alertes'] / ALERTES)} alertes sur 5 sont fausses. "
            "Une alerte veut dire « regardez de plus près », rien de plus.")
    st.write(f"Répondre toujours « pas de faillite » serait exact à {pour_cent(TEST['saines'] / len(x_test))}, sans "
             "jamais rien repérer. C'est pourquoi nous ne montrons pas l'exactitude.")
    st.subheader("Pourquoi ce modèle ?")
    st.write("Les cinq modèles se valent presque. Nous avons gardé le plus simple, parce qu'il peut montrer "
             "l'effet de chaque ratio. Il classe un peu moins bien que les autres.")
    st.dataframe(pd.DataFrame([{
        "Modèle": n + (" (choisi)" if n == RESULTATS["modele"] else ""),
        "Faillites repérées": f"{m['test']['faillites_reperees']} sur {m['test']['faillites']}",
        "Fausses alertes": m["test"]["fausses_alertes"],
        "AUC": nombre(m["test"]["auc"], 2), "Précision moyenne": nombre(m["test"]["precision_moyenne"], 2),
    } for n, m in RESULTATS["comparaison"].items()]), hide_index=True, width="stretch")
    st.caption("AUC : 0,5 pour le hasard, 1 pour un classement parfait. Précision moyenne : 0,03 pour le hasard, 1 au mieux. "
               "Les seuils ont été choisis sur les entreprises d'entraînement seulement.")

with donnees:
    st.subheader("Un ratio à la fois")
    ratio = st.selectbox("Ratio à regarder", detecteur.utiles, index=detecteur.utiles.index("Persistent EPS in the Last Four Seasons"),
                         format_func=nom)
    st.write(RATIOS[ratio][1])
    groupes = np.ceil(10 * x[ratio].rank(method="first") / len(x)).astype(int)
    parts = 100 * y.groupby(groupes).mean()
    figure = go.Figure(go.Bar(x=parts.index, y=parts, marker_color=BAISSE, text=["< 1 %" if 0 < v < 0.5 else f"{v:.0f} %" for v in parts],
                              textposition="outside", cliponaxis=False,
                              hovertemplate="Groupe %{x} sur 10<br>%{y:.1f} % de faillites<extra></extra>"))
    figure.update_layout(height=340, margin=dict(l=0, r=0, t=30, b=0), font_size=14,
                         xaxis=dict(title="Entreprises rangées en 10 groupes, du ratio le plus bas au plus haut", dtick=1),
                         yaxis=dict(title="Part de faillites", ticksuffix=" %", gridcolor="#e4e9ef"))
    st.plotly_chart(figure, width="stretch", config=GRAPHIQUE)
    st.subheader("D'où viennent ces données ?")
    st.markdown("""
- 6 819 lignes, 220 faillites (3 %), 95 ratios. Entreprises taïwanaises, de 1999 à 2009.
- Source : *Taiwanese Bankruptcy Prediction* (2020), UCI Machine Learning Repository,
  [doi.org/10.24432/C5004D](https://doi.org/10.24432/C5004D), licence CC BY 4.0. Collecte : Taiwan Economic Journal.
- Beaucoup de ratios ont été ramenés entre 0 et 1 avant la publication. On ne peut donc pas y comparer les comptes d'une vraie entreprise.
- Le fichier ne donne ni le nom ni l'année. Une même entreprise pourrait y figurer plusieurs fois.
""")

with fichier:
    st.subheader("Analyser un fichier CSV")
    st.write("Le fichier doit avoir les **mêmes colonnes et la même échelle** que les données de Taïwan. "
             "Les comptes d'une entreprise réelle ne conviennent pas.")
    st.write("Il est envoyé au serveur qui fait tourner cette page. Notre code ne l'enregistre pas.")
    st.download_button("Télécharger un exemple", x_test.loc[ordre[:20], detecteur.utiles].to_csv(index=False),
                       "exemple.csv", "text/csv")
    envoye = st.file_uploader("Fichier CSV", type="csv")
    if envoye is not None:
        try:
            bonnes, ecartees, dehors = verifier(lire_csv(envoye.getvalue()), detecteur)
        except ValueError as e:
            st.error(str(e))
        else:
            if ecartees:
                st.warning(f"{ecartees} ligne(s) écartée(s) : une valeur manque ou n'est pas un nombre.")
            if dehors:
                st.error("Ces ratios ne sont pas à la même échelle que les données de Taïwan, donc les scores n'ont "
                         "probablement aucun sens : " + ", ".join(nom(c) for c in dehors) + ".")
            s = detecteur.score(bonnes)
            sortie = pd.DataFrame({"Ligne": bonnes.index + 2, "Score sur 100": (100 * s).round().astype(int),
                                   "Réponse": np.where(s >= detecteur.seuil, "Alerte : à vérifier", "Pas d'alerte")})
            st.write(f"**{int((s >= detecteur.seuil).sum())} alerte(s) sur {len(s)} ligne(s).** {LIMITES}")
            st.dataframe(sortie.sort_values("Score sur 100", ascending=False), hide_index=True, width="stretch")
            st.download_button("Télécharger les scores", sortie.to_csv(index=False), "scores.csv", "text/csv")
