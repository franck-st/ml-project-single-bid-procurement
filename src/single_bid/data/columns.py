"""columns the models can use"""

ALLOWED = [
    "objet", "codeCPV", "procedure", "type", "nature", "dureeMois",
    "formePrix", "typesPrix", "techniques",
    "acheteur_categorie", "acheteur_departement_code", "acheteur_population",
]

# "type" is computed from the CPV code, so it would give the sector away
REMOVED = {
    "sector": ["codeCPV", "type"],
    "amount": [],
    "single_bid": [],
}

TARGET = {
    "sector": "cpv_division",
    "amount": "montant",
    "single_bid": "offresRecues",
}


def features(task):
    return [c for c in ALLOWED if c not in REMOVED[task]]
