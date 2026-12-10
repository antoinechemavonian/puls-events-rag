import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import DeterministicFakeEmbedding

from scripts.build_index import build_vectorstore, events_to_documents


def sample_df():
    def row(i, corps):
        return dict(id=str(i), titre=f"Événement {i}", lieu="Salle", ville="Paris",
                    departement="Paris", adresse="1 rue X", url="http://x",
                    date_debut=pd.Timestamp("2025-12-01 20:00", tz="UTC"),
                    date_fin=pd.Timestamp("2025-12-01 22:00", tz="UTC"), corps=corps)
    return pd.DataFrame([row(1, "Concert de jazz. " * 10),
                         row(2, "Exposition de photos. " * 100),   # texte long
                         row(3, "Atelier pour enfants. " * 10)])


def test_chunking_couvre_tous_les_evenements():
    docs = events_to_documents(sample_df(), chunk_size=800, chunk_overlap=100)
    assert {d.metadata["event_id"] for d in docs} == {"1", "2", "3"}
    assert sum(d.metadata["event_id"] == "2" for d in docs) > 1   # événement long découpé
    assert all(len(d.page_content) < 1000 for d in docs)
    for key in ("titre", "url", "lieu", "ville", "date_debut", "date_fin"):
        assert all(key in d.metadata for d in docs)


def test_index_complet_sauvegarde_et_recherche(tmp_path):
    emb = DeterministicFakeEmbedding(size=32)
    docs = events_to_documents(sample_df())
    store = build_vectorstore(docs, emb, batch_size=2)
    assert store.index.ntotal == len(docs)

    store.save_local(str(tmp_path))
    loaded = FAISS.load_local(str(tmp_path), emb,
                              allow_dangerous_deserialization=True, normalize_L2=True)
    assert loaded.index.ntotal == len(docs)
    best = loaded.similarity_search(docs[0].page_content, k=1)[0]
    assert best.metadata["event_id"] == docs[0].metadata["event_id"]
