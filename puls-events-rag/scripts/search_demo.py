"""Test de recherche manuel dans l'index Faiss."""
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_mistralai import MistralAIEmbeddings

load_dotenv()
store = FAISS.load_local(
    "data/index", MistralAIEmbeddings(model="mistral-embed"),
    allow_dangerous_deserialization=True,  # fichier produit par nous
    normalize_L2=True,
)
for q in ["concert de jazz", "activités pour enfants", "exposition de photographie"]:
    print("\n" + q)
    for doc, score in store.similarity_search_with_score(q, k=3):
        m = doc.metadata
        print(f"  {score:.3f} | {m['titre']} | {m['ville']} | {m['date_debut'][:10]}")
