import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from evaluer import mesurer, seuil_pour  # noqa: E402
from faillite.fichier import lire_csv, verifier  # noqa: E402
from faillite.modele import Detecteur, charger, nouveau_modele, separer  # noqa: E402
from faillite.pdf import creer_pdf  # noqa: E402
from faillite.textes import RATIOS, nombre  # noqa: E402

RESULTATS = json.loads((RACINE / "models" / "resultats.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def tout():
    ratios, faillite = charger()
    x, x_test, y, y_test = separer(ratios, faillite)
    return Detecteur(x, y, RESULTATS["seuil"]), x, x_test, y, y_test


def test_les_donnees_brutes_donnent_les_resultats_annonces(tout):
    """L'ancienne application recevait des données non préparées et ne repérait aucune faillite."""
    detecteur, _, x_test, _, y_test = tout
    mesure = mesurer(y_test, detecteur.score(x_test), detecteur.seuil)
    for cle, valeur in RESULTATS["test"].items():
        assert mesure[cle] == pytest.approx(valeur, abs=1 if isinstance(valeur, int) else 0.005), cle
    assert mesure["faillites_reperees"] > 30


def test_le_detecteur_est_bien_le_modele_evalue(tout):
    detecteur, x, x_test, y, _ = tout
    assert np.allclose(detecteur.score(x_test), nouveau_modele().fit(x, y).predict_proba(x_test)[:, 1])


def test_les_effets_expliquent_tout_le_score(tout):
    detecteur, _, x_test, *_ = tout
    ligne = x_test.iloc[[7]]
    e = detecteur.expliquer(ligne)
    total = e.effet.sum() + detecteur.regression.intercept_[0]
    assert 1 / (1 + np.exp(-total)) == pytest.approx(detecteur.score(ligne)[0])
    assert list(e.effet.abs()) == sorted(e.effet.abs(), reverse=True)


def test_le_sens_de_deux_ratios(tout):
    """Moins de bénéfice ou plus de dettes ne doit jamais faire baisser le risque."""
    detecteur, x, x_test, *_ = tout
    ligne, base = x_test.iloc[[7]].copy(), detecteur.score(x_test.iloc[[7]])[0]
    for ratio, valeur in (("Persistent EPS in the Last Four Seasons", 0.01), ("Total debt/Total net worth", 0.99)):
        pire = ligne.assign(**{ratio: x[ratio].quantile(valeur)})
        assert detecteur.score(pire)[0] > base


def test_seuil_et_mesures():
    faillite, score = [1, 1, 1, 1, 1, 0, 0], [.9, .8, .7, .6, .1, .65, .2]
    assert seuil_pour(faillite, score, 0.8) == 0.6
    m = mesurer(faillite, score, 0.6)
    assert (m["faillites_reperees"], m["faillites"], m["fausses_alertes"], m["saines"]) == (4, 5, 1, 2)


def test_chaque_ratio_a_son_texte(tout):
    assert set(tout[0].utiles) == set(RATIOS) == set(RESULTATS["ratios"])


def test_refuse_de_repondre_sans_les_ratios(tout):
    detecteur, _, x_test, *_ = tout
    with pytest.raises(ValueError, match="il manque 12 des 12"):
        verifier(lire_csv(b"produit,ventes\nA,3\nB,4"), detecteur)
    with pytest.raises(ValueError, match="Quick Ratio"):
        detecteur.score(x_test.drop(columns="Quick Ratio"))
    with pytest.raises(ValueError, match="vides"):
        detecteur.score(x_test.assign(**{"Quick Ratio": np.nan}))


@pytest.mark.parametrize("options", [{}, {"sep": ";", "decimal": ","}, {"sep": "\t"}, {"encoding": "utf-8-sig"}])
def test_les_csv_courants_donnent_les_memes_scores(tout, options):
    detecteur, _, x_test, *_ = tout
    sortie = io.BytesIO()
    x_test[:30].assign(société="é").to_csv(sortie, index=False, **{"encoding": "cp1252"} | options)
    bonnes, ecartees, dehors = verifier(lire_csv(sortie.getvalue()), detecteur)
    assert ecartees == 0 and not dehors
    assert np.allclose(detecteur.score(bonnes), detecteur.score(x_test[:30]))


def test_lignes_incompletes_et_mauvaise_echelle(tout):
    detecteur, _, x_test, *_ = tout
    t = x_test[detecteur.utiles][:10].astype(object).reset_index(drop=True)
    t.iloc[2, 0], t.iloc[5, 1] = "abc", None
    t["Borrowing dependency"] = 45.0  # un pourcentage au lieu d'une valeur entre 0 et 1
    bonnes, ecartees, dehors = verifier(lire_csv(t.to_csv(index=False).encode()), detecteur)
    assert ecartees == 2 and list(bonnes.index) == [0, 1, 3, 4, 6, 7, 8, 9] and dehors == ["Borrowing dependency"]


@pytest.mark.parametrize("octets", [b"", b"a,b\n", b"\x81\x8d\x00", b'a,b\n"1,2\n3'])
def test_un_mauvais_fichier_donne_une_phrase(octets):
    with pytest.raises(ValueError, match="fichier|Fichier"):
        lire_csv(octets)


def test_pdf(tout):
    pypdf = pytest.importorskip("pypdf")
    detecteur, _, x_test, *_ = tout
    pdf = creer_pdf("Entreprise n° 8", 0.91, 0.65, detecteur.expliquer(x_test.iloc[[7]]), "Projet étudiant.")
    pages = pypdf.PdfReader(io.BytesIO(pdf)).pages
    texte = pages[0].extract_text()
    assert len(pages) == 1 and "Alerte : à vérifier" in texte and "91 sur 100" in texte and "Projet étudiant" in texte


def application():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(RACINE / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not app.exception
    return app


def test_la_page_dit_ce_que_dit_le_modele(tout):
    detecteur, _, x_test, _, y_test = tout
    app = application()
    for groupe, alerte in (("Avec alerte", True), ("Sans alerte", False)):
        app.selectbox[0].set_value(groupe).run()
        numero = int(app.selectbox[1].value)
        score = detecteur.score(x_test.loc[[numero]])[0]
        assert (score >= detecteur.seuil) == alerte
        boites = app.error if alerte else app.success
        assert len(boites) == 1 and f"{100 * score:.0f} sur 100" in boites[0].value
        verite = "a fait faillite" if y_test[numero] else "n’a pas fait faillite"
        assert any(f"Cette entreprise {verite}" in m.value for m in app.markdown)


def test_changer_un_ratio_change_le_score():
    app = application()
    app.slider[0].set_value(1 if app.slider[0].value > 50 else 99).run()
    assert not app.exception and any("Le score passerait de" in m.value for m in app.markdown)


@pytest.mark.parametrize("contenu, attendu", [(b"a,b\n1,2", "il manque 12"), (None, None)])
def test_envoi_d_un_fichier(tout, monkeypatch, contenu, attendu):
    import streamlit as st
    contenu = contenu or tout[2][:15].to_csv(index=False).encode()
    monkeypatch.setattr(st, "file_uploader", lambda *a, **k: io.BytesIO(contenu))
    app = application()
    if attendu:
        assert any(attendu in e.value for e in app.error)
    else:
        assert any("sur 15 ligne(s)" in m.value for m in app.markdown)


def test_le_readme_donne_les_chiffres_mesures():
    lisez, t = (RACINE / "README.md").read_text(encoding="utf-8"), RESULTATS["test"]
    assert f"{t['faillites_reperees']} sur {t['faillites']}" in lisez
    assert f"{t['fausses_alertes']} sur {nombre(t['saines'])}".replace("\u202f", " ") in lisez
    for n, m in RESULTATS["comparaison"].items():
        ligne = next(x for x in lisez.splitlines() if x.startswith(f"| {n}"))
        assert re.findall(r"\d+", ligne.split("|")[4])[0] == str(m["test"]["faillites_reperees"])
        assert str(m["test"]["fausses_alertes"]) in ligne
