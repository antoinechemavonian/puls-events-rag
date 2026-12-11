"""Test de recherche manuel dans l'index Faiss."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402
from langchain_community.vectorstores import FAISS  # noqa: E402

from rag.providers import get_embeddings  # noqa: E402

load_dotenv()
store = FAISS.load_local(
    "data/index", get_embeddings(),
    allow_dangerous_deserialization=True,  # fichier produit par nous
    normalize_L2=True,
)
for q in ["concert de jazz", "activités pour enfants", "exposition de photographie"]:
    print("\n" + q)
    for doc, score in store.similarity_search_with_score(q, k=3):
        m = doc.metadata
        print(f"  {score:.3f} | {m['titre']} | {m['ville']} | {m['date_debut'][:10]}")
