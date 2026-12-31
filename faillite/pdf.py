"""Le résultat d'une entreprise sur une page PDF."""
from datetime import date
from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from faillite.textes import nom


def creer_pdf(titre, score, seuil, explication, limites):
    """titre : quelle entreprise. explication : le tableau de Detecteur.expliquer."""
    sortie, styles = BytesIO(), getSampleStyleSheet()
    lignes = [["Ratio", "Rang parmi les entreprises", "Effet sur le score"]]
    for r in explication.itertuples():
        effet = "augmente le risque" if r.effet > 0 else "réduit le risque"
        lignes.append([nom(r.ratio), f"{100 * r.rang:.0f} sur 100", effet if abs(r.effet) >= 0.05 else "presque aucun"])
    tableau = Table(lignes, hAlign="LEFT", colWidths=[210, 150, 120])
    tableau.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a5f")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 9), ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9d1da")),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    reponse = "Alerte : à vérifier" if score >= seuil else "Pas d'alerte du modèle"
    SimpleDocTemplate(sortie, pagesize=A4, title="Risque de faillite", lang="fr").build([
        Paragraph("Risque de faillite : résultat du modèle", styles["Title"]),
        Paragraph(f"{titre}. Document du {date.today():%d/%m/%Y}.", styles["Normal"]), Spacer(1, 14),
        Paragraph(reponse, styles["Heading1"]),
        Paragraph(f"Score de risque : {100 * score:.0f} sur 100. Le modèle alerte à partir de {100 * seuil:.0f}.",
                  styles["Normal"]), Spacer(1, 14),
        Paragraph("Ce qui compte dans ce score", styles["Heading2"]), tableau, Spacer(1, 14),
        Paragraph("À savoir", styles["Heading2"]), Paragraph(limites, styles["Normal"])])
    return sortie.getvalue()
