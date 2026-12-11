"""Construction de l'index vectoriel Faiss à partir des événements pré-traités."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter



def s(value):
    """Valeur texte propre (NaN -> chaîne vide)."""
    return value if isinstance(value, str) else ""


def events_to_documents(df, chunk_size=800, chunk_overlap=100):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    docs = []
    for r in df.to_dict("records"):
        entete = (f"{r['titre']} | {s(r['lieu'])}, {s(r['ville'])} | "
                  f"du {r['date_debut']:%d/%m/%Y} au {r['date_fin']:%d/%m/%Y}")
        for i, chunk in enumerate(splitter.split_text(r["corps"])):
            docs.append(Document(
                page_content=f"{entete}\n{chunk}",
                metadata={
                    "event_id": str(r["id"]),
                    "chunk": i,
                    "titre": r["titre"],
                    "url": s(r["url"]),
                    "lieu": s(r["lieu"]),
                    "adresse": s(r["adresse"]),
                    "ville": s(r["ville"]),
                    "departement": s(r["departement"]),
                    "date_debut": r["date_debut"].isoformat(),
                    "date_fin": r["date_fin"].isoformat(),
                },
            ))
    return docs


def build_vectorstore(docs, embeddings, batch_size=64, max_retries=5):
    store = None
    for start in range(0, len(docs), batch_size):
        batch = docs[start:start + batch_size]
        for attempt in range(max_retries):
            try:
                if store is None:
                    store = FAISS.from_documents(batch, embeddings, normalize_L2=True)
                else:
                    store.add_documents(batch)
                break
            except Exception as e:  # limite de débit, erreur réseau...
                wait = 2 ** attempt
                print(f"Erreur : {e}. Nouvel essai dans {wait}s")
                time.sleep(wait)
        else:
            raise RuntimeError(f"Échec définitif sur le lot commençant à {start}")
        print(f"{min(start + batch_size, len(docs))}/{len(docs)} chunks indexés")
    return store


def main():
    load_dotenv()
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/processed/events.parquet")
    p.add_argument("--index-dir", default="data/index")
    p.add_argument("--chunk-size", type=int, default=800)
    p.add_argument("--chunk-overlap", type=int, default=100)
    p.add_argument("--limit", type=int, default=None,
                   help="Indexer seulement les N premiers événements (test)")
    a = p.parse_args()

    from rag.providers import get_embeddings

    df = pd.read_parquet(a.input)
    if a.limit:
        df = df.head(a.limit)
    docs = events_to_documents(df, a.chunk_size, a.chunk_overlap)
    print(f"{len(df)} événements -> {len(docs)} chunks")

    store = build_vectorstore(docs, get_embeddings())

    # Vérifications : tout est bien indexé
    if store.index.ntotal != len(docs):
        raise RuntimeError("Nombre de vecteurs différent du nombre de chunks")
    indexed_ids = {d.metadata["event_id"] for d in store.docstore._dict.values()}
    missing = set(df["id"].astype(str)) - indexed_ids
    if missing:
        raise RuntimeError(f"{len(missing)} événements non indexés")

    out = Path(a.index_dir)
    out.mkdir(parents=True, exist_ok=True)
    store.save_local(str(out))
    manifest = {
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "embedding_provider": os.getenv("EMBEDDINGS_PROVIDER", "local"),
        "n_events": len(df),
        "n_chunks": len(docs),
        "dimension": store.index.d,
        "index_type": type(store.index).__name__,
        "chunk_size": a.chunk_size,
        "chunk_overlap": a.chunk_overlap,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Index sauvegardé :", manifest)


if __name__ == "__main__":
    main()
