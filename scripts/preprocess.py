"""Pré-traitement OpenAgenda : filtre zone + période, nettoyage, texte à indexer."""
import argparse
import html
import json
import re
from pathlib import Path

import pandas as pd

# Noms de colonnes possibles selon la langue du portail (français ou anglais)
CANDIDATES = {
    "id": ["Identifiant", "ID"],
    "titre": ["Titre", "Title"],
    "description": ["Description"],
    "description_longue": ["Description longue", "Long description"],
    "mots_cles": ["Mots clés", "Keywords"],
    "url": ["URL canonique", "Canonical URL", "URL"],
    "maj": ["Dernière mise à jour", "Last update"],
    "date_debut": ["Première date - Début", "First date - Beginning"],
    "date_fin": ["Dernière date - Fin", "Last date - End"],
    "lieu": ["Nom du lieu", "Place name"],
    "adresse": ["Adresse", "Address"],
    "code_postal": ["Code postal", "Postal code"],
    "ville": ["Ville", "City"],
    "departement": ["Département", "Department"],
    "region": ["Région", "Region"],
    "coordonnees": ["Coordonnées géographiques", "Coordinates"],
    "etat": ["État de l'événement", "Event status", "Status", "State"],
}
OPTIONAL = {"etat", "coordonnees", "url", "mots_cles", "description_longue"}
ID_ANNULE = 6
TZ = "Europe/Paris"


def resolve_columns(available):
    """Associe les colonnes du fichier à nos noms internes."""
    mapping, missing = {}, []
    for key, names in CANDIDATES.items():
        found = next((n for n in names if n in available), None)
        if found:
            mapping[found] = key
        elif key not in OPTIONAL:
            missing.append(key)
    if missing:
        raise ValueError(f"Colonnes introuvables : {missing}. "
                         f"Colonnes du fichier : {list(available)}")
    return mapping


def load_raw(path):
    if str(path).endswith(".parquet"):
        import pyarrow.parquet as pq
        mapping = resolve_columns(pq.read_schema(path).names)
        df = pd.read_parquet(path, columns=list(mapping))
    else:
        header = pd.read_csv(path, sep=";", encoding="utf-8-sig", nrows=0).columns
        mapping = resolve_columns(list(header))
        df = pd.read_csv(path, sep=";", encoding="utf-8-sig",
                         usecols=list(mapping), dtype=str)
    df = df.rename(columns=mapping)
    for key in CANDIDATES:          # colonnes facultatives absentes -> vides
        if key not in df.columns:
            df[key] = ""
    return df


def clean_html(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def etat_id(value):
    try:
        return json.loads(value)["id"]
    except (TypeError, ValueError, KeyError):
        return None


def build_text(r):
    parts = [
        f"Titre : {r['titre']}",
        f"Lieu : {r['lieu']}, {r['ville']}",
        f"Dates : du {r['date_debut']:%d/%m/%Y} au {r['date_fin']:%d/%m/%Y}",
        f"Description : {r['corps']}",
    ]
    if r["mots_cles"]:
        parts.append(f"Mots-clés : {r['mots_cles']}")
    return "\n".join(parts)


def preprocess(df, zone_col, zone_value, ref_date, history_days=365, min_len=20):
    df = df.copy()
    for c in ["titre", "description", "description_longue", "mots_cles", "lieu", "ville"]:
        df[c] = df[c].fillna("")
    # Zone
    mask = df[zone_col].fillna("").str.casefold() == zone_value.casefold()
    df = df[mask].copy()
    # Période : tout événement qui se termine après (référence - 1 an)
    # Dates converties en heure de Paris pour que les jours affichés soient corrects
    for c in ("date_debut", "date_fin"):
        df[c] = pd.to_datetime(df[c], utc=True, errors="coerce").dt.tz_convert(TZ)
    df = df.dropna(subset=["date_debut", "date_fin"])
    df = df[df["date_fin"] >= ref_date - pd.Timedelta(days=history_days)].copy()
    # Événements annulés
    df = df[df["etat"].map(etat_id) != ID_ANNULE].copy()
    # Nettoyage du texte
    df["description"] = df["description"].map(clean_html)
    df["description_longue"] = df["description_longue"].map(clean_html)
    df["corps"] = [max(a, b, key=len)
                   for a, b in zip(df["description"], df["description_longue"])]
    df = df[(df["titre"].str.strip() != "") & (df["corps"].str.len() >= min_len)]
    # Doublons (même id, ou même événement publié par plusieurs agendas)
    df = df.drop_duplicates(subset="id")
    df = df.drop_duplicates(subset=["titre", "date_debut", "lieu"])
    df["texte"] = [build_text(r) for r in df.to_dict("records")]
    return df.reset_index(drop=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/raw/evenements-publics-openagenda.csv")
    p.add_argument("--output", default="data/processed/events.parquet")
    p.add_argument("--zone-col", default="region",
                   choices=["region", "departement", "ville"])
    p.add_argument("--zone", default="Île-de-France")
    p.add_argument("--ref-date", default=None,
                   help="AAAA-MM-JJ ; défaut : dernière mise à jour du fichier")
    p.add_argument("--history-days", type=int, default=365)
    a = p.parse_args()

    raw = load_raw(a.input)
    ref = (pd.Timestamp(a.ref_date, tz="UTC") if a.ref_date
           else pd.to_datetime(raw["maj"], utc=True, errors="coerce").max())
    df = preprocess(raw, a.zone_col, a.zone, ref, a.history_days)

    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.output, index=False)
    print(f"Date de référence : {ref:%Y-%m-%d}  (dernière mise à jour du fichier)")
    print(f"{len(raw)} événements bruts -> {len(df)} retenus ({a.zone_col} = {a.zone})")
    print(f"Période couverte : {df['date_debut'].min():%Y-%m-%d} -> {df['date_fin'].max():%Y-%m-%d}")
    print(f"Longueur moyenne du texte : {df['texte'].str.len().mean():.0f} caractères")


if __name__ == "__main__":
    main()