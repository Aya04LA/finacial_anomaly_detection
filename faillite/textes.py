"""Les ratios du modèle, expliqués en français."""

RATIOS = {
    "ROA(C) before interest and depreciation before interest":
        ("Rentabilité des actifs", "Résultat avant intérêts et amortissements, rapporté à tout ce que possède l'entreprise."),
    "Non-industry income and expenditure/revenue":
        ("Résultat hors activité", "Gains et pertes qui ne viennent pas du métier de l'entreprise, rapportés au chiffre d'affaires."),
    "Interest-bearing debt interest rate":
        ("Taux d'intérêt de la dette", "Intérêts payés, rapportés aux dettes qui portent intérêt."),
    "Net Value Per Share (B)":
        ("Valeur nette par action", "Ce qui resterait par action après le paiement de toutes les dettes."),
    "Persistent EPS in the Last Four Seasons":
        ("Bénéfice par action sur un an", "Bénéfice régulier par action, sur les quatre derniers trimestres."),
    "Quick Ratio":
        ("Liquidité immédiate", "Argent disponible rapidement, rapporté aux dettes à payer bientôt."),
    "Total debt/Total net worth":
        ("Dettes par rapport aux fonds propres", "Total des dettes, rapporté à l'argent propre de l'entreprise."),
    "Borrowing dependency":
        ("Dépendance aux emprunts", "Part du financement qui vient d'emprunts."),
    "Total Asset Turnover":
        ("Rotation des actifs", "Chiffre d'affaires produit avec ce que possède l'entreprise."),
    "Inventory/Working Capital":
        ("Stocks par rapport au fonds de roulement", "Part de l'argent du quotidien immobilisée dans les stocks."),
    "Liability-Assets Flag":
        ("Dettes supérieures aux actifs", "Vaut 1 si l'entreprise doit plus qu'elle ne possède, sinon 0."),
    "Degree of Financial Leverage (DFL)":
        ("Levier financier", "Sensibilité du bénéfice au poids des intérêts."),
}


def nom(ratio):
    return RATIOS[ratio][0]


def nombre(valeur, decimales=0):
    """6 819 ou 0,75, comme on l'écrit en français."""
    return f"{valeur:,.{decimales}f}".replace(",", "\u202f").replace(".", ",")


def pour_cent(part):
    return f"{100 * part:.0f}\u00a0%"
