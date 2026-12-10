import pytest
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag.chain import build_rag_chain, format_docs, retrieve_events

REF = "2025-11-15"


def doc(eid, chunk, fin):
    return Document(
        page_content=f"Événement {eid}\nchunk {chunk}",
        metadata=dict(event_id=str(eid), chunk=chunk, titre=f"Événement {eid}",
                      url=f"http://x/{eid}", lieu="Salle", adresse="1 rue X",
                      ville="Paris", date_debut=fin, date_fin=fin))


@pytest.fixture
def store():
    docs = [doc(1, 0, "2025-12-01T20:00:00+00:00"),
            doc(1, 1, "2025-12-01T20:00:00+00:00"),   # 2e chunk du même événement
            doc(2, 0, "2025-12-05T20:00:00+00:00"),
            doc(3, 0, "2024-01-01T20:00:00+00:00")]   # événement passé
    return FAISS.from_documents(docs, DeterministicFakeEmbedding(size=32),
                                normalize_L2=True)


def test_retrieve_deduplique_et_exclut_les_evenements_passes(store):
    ids = [d.metadata["event_id"] for d in retrieve_events(store, "jazz", k=5, ref_date=REF)]
    assert sorted(ids) == ["1", "2"]          # pas de doublon, pas l'événement 3


def test_format_docs():
    assert format_docs([]) == "Aucun événement trouvé."
    assert "http://x/1" in format_docs([doc(1, 0, "2025-12-01T20:00:00+00:00")])


def test_chaine_renvoie_reponse_et_sources(store):
    chain = build_rag_chain(store, FakeListChatModel(responses=["Réponse test"]),
                            k=2, ref_date=REF)
    out = chain.invoke("Un concert ?")
    assert out["answer"] == "Réponse test"
    assert {s["titre"] for s in out["sources"]} == {"Événement 1", "Événement 2"}
    assert {s["event_id"] for s in out["sources"]} == {"1", "2"}
    assert all({"titre", "url", "date_debut"} <= s.keys() for s in out["sources"])


def test_chaine_sans_resultat(store):
    chain = build_rag_chain(store, FakeListChatModel(responses=["Rien trouvé"]),
                            k=2, ref_date="2030-01-01")
    out = chain.invoke("Un concert ?")
    assert out["sources"] == []
