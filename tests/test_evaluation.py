import pandas as pd

from rag.evaluation import parse_verdict, retrieval_hit, summarize
from scripts.make_eval_set import build_eval_items


def test_parse_verdict():
    assert parse_verdict("Correcte.") == "correcte"
    assert parse_verdict("incorrecte") == "incorrecte"      # ne doit pas être lu « correcte »
    assert parse_verdict("Partielle : il manque la date") == "partielle"
    assert parse_verdict("???") == "indetermine"


def test_retrieval_hit():
    sources = [{"event_id": "12"}, {"event_id": "34"}]
    assert retrieval_hit({"event_id": "34"}, sources) is True
    assert retrieval_hit({"event_id": "99"}, sources) is False
    assert retrieval_hit({"event_id": None}, sources) is None


def test_summarize():
    res = [{"hit": True, "verdict": "correcte"},
           {"hit": False, "verdict": "partielle"},
           {"hit": None, "verdict": "incorrecte"},
           {"hit": True, "verdict": "indetermine"}]
    s = summarize(res)
    assert s["retrieval_hit_rate"] == 2 / 3
    assert s["score"] == (1 + 0.5 + 0) / 3        # l'indéterminé n'est pas compté
    assert s["verdicts"]["indetermine"] == 1


def _df():
    def row(i, titre, fin):
        d = pd.Timestamp("2025-12-01 20:00", tz="Europe/Paris")
        return dict(id=i, titre=titre, lieu="Salle", ville="Paris", date_debut=d,
                    date_fin=pd.Timestamp(fin, tz="Europe/Paris"))
    return pd.DataFrame([row(1, "A", "2025-12-01 22:00"), row(2, "B", "2025-12-03 22:00"),
                         row(3, "C", "2024-01-01 22:00"),             # terminé : exclu
                         row(4, "D", "2025-12-05 22:00"), row(5, "D", "2025-12-06 22:00")])  # titre ambigu


def test_build_eval_items():
    items = build_eval_items(_df(), n=10, seed=1, ref_date="2025-11-15")
    events = [i for i in items if i["type"] == "evenement"]
    assert sorted(i["event_id"] for i in events) == ["1", "2"]     # ni C (passé) ni D (doublon)
    assert any("le 01/12/2025" in i["reference_answer"] for i in events)
    assert sum(i["event_id"] is None for i in items) == 3          # questions négatives
    assert len({i["id"] for i in items}) == len(items)
