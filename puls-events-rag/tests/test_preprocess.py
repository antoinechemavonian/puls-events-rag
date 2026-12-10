import pandas as pd

from scripts.preprocess import clean_html, preprocess

REF = pd.Timestamp("2025-11-15", tz="UTC")
LONG = "Un concert de jazz avec plusieurs artistes invités. " * 3


def event(**kw):
    base = dict(
        id="1", titre="Concert", description=LONG, description_longue="",
        mots_cles="", url="u", maj="2025-11-01", lieu="Salle", adresse="a",
        code_postal="75001", ville="Paris", departement="Paris",
        region="Île-de-France", coordonnees="", etat='{"id": 1}',
        date_debut="2025-12-01T20:00:00+01:00", date_fin="2025-12-01T22:00:00+01:00",
    )
    base.update(kw)
    return base


def run(rows):
    return preprocess(pd.DataFrame(rows), "region", "Île-de-France", REF)


def test_clean_html():
    assert clean_html("<p>Salut&nbsp;<b>toi</b></p>").replace("\xa0", " ") == "Salut toi"
    assert clean_html(None) == ""


def test_filtre_zone():
    out = run([event(id="1"), event(id="2", region="Occitanie", titre="Autre")])
    assert out["id"].tolist() == ["1"]


def test_filtre_periode():
    ancien = event(id="2", titre="Ancien", date_debut="2023-01-01T20:00:00+01:00",
                   date_fin="2023-01-01T22:00:00+01:00")
    assert run([event(), ancien])["id"].tolist() == ["1"]


def test_exclut_annules_et_donnees_manquantes():
    rows = [event(id="1"),
            event(id="2", titre="Annulé", etat='{"id": 6}'),
            event(id="3", titre=""),
            event(id="4", titre="Vide", description="")]
    assert run(rows)["id"].tolist() == ["1"]


def test_texte_propre_et_ids_uniques():
    rows = [event(id="1", description="<p>" + LONG + "</p>"),
            event(id="1", titre="Doublon")]
    out = run(rows)
    assert out["id"].is_unique
    assert "<" not in out.loc[0, "texte"]
    assert out.loc[0, "texte"].startswith("Titre : Concert")


def test_date_affichee_en_heure_de_paris():
    # 00h30 à Paris = 23h30 la veille en UTC : le jour affiché doit rester le 2 décembre
    out = run([event(date_debut="2025-12-02T00:30:00+01:00", date_fin="2025-12-02T02:00:00+01:00")])
    assert "du 02/12/2025" in out.loc[0, "texte"]
