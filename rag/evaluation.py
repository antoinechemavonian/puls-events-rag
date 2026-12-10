"""Métriques d'évaluation du système RAG (fonctions pures, testables sans API)."""
import re
import unicodedata

PONDERATION = {"correcte": 1.0, "partielle": 0.5, "incorrecte": 0.0}


def normalize(text):
    text = unicodedata.normalize("NFD", str(text).lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def retrieval_hit(item, sources):
    """True si l'événement attendu figure dans les sources. None si non applicable."""
    if item.get("event_id") is None:
        return None
    return any(str(s.get("event_id")) == str(item["event_id"]) for s in sources)


def parse_verdict(text):
    """Extrait correcte / partielle / incorrecte de la réponse du juge."""
    m = re.search(r"(incorrect|partiel|correct)", normalize(text))
    if not m:
        return "indetermine"
    return {"incorrect": "incorrecte", "partiel": "partielle", "correct": "correcte"}[m.group(1)]


def summarize(results):
    hits = [r["hit"] for r in results if r["hit"] is not None]
    verdicts = [r["verdict"] for r in results]
    judged = [v for v in verdicts if v in PONDERATION]
    return {
        "n_questions": len(results),
        "retrieval_hit_rate": sum(hits) / len(hits) if hits else None,
        "verdicts": {v: verdicts.count(v) for v in
                     ("correcte", "partielle", "incorrecte", "indetermine")},
        "score": sum(PONDERATION[v] for v in judged) / len(judged) if judged else None,
    }
