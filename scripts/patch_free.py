from pathlib import Path


def rep(path, old, new):
    p = Path(path)
    s = p.read_text(encoding="utf-8")
    assert old in s, f"Bloc introuvable dans {path} : {old[:60]!r}"
    p.write_text(s.replace(old, new, 1), encoding="utf-8")


SYSPATH = "sys.path.insert(0, str(Path(__file__).resolve().parent.parent))"

Path("rag/providers.py").write_text('''"""Fournisseurs d'embeddings et de LLM : gratuits par défaut, API Mistral en option."""
import os

from langchain_huggingface import HuggingFaceEmbeddings

LOCAL_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"


class E5Embeddings(HuggingFaceEmbeddings):
    """Le modèle E5 attend les préfixes « passage: » (documents) et « query: » (questions)."""

    def embed_documents(self, texts):
        return super().embed_documents([f"passage: {t}" for t in texts])

    def embed_query(self, text):
        return super().embed_query(f"query: {text}")


def get_embeddings():
    """EMBEDDINGS_PROVIDER=local (défaut, gratuit) ou mistral (payant)."""
    if os.getenv("EMBEDDINGS_PROVIDER", "local") == "mistral":
        from langchain_mistralai import MistralAIEmbeddings
        return MistralAIEmbeddings(model="mistral-embed")
    return E5Embeddings(model_name=LOCAL_EMBEDDING_MODEL,
                        encode_kwargs={"normalize_embeddings": True})


def get_llm(temperature=0.2):
    """LLM_PROVIDER=github (défaut, gratuit : Mistral Small via GitHub Models) ou mistral (payant)."""
    if os.getenv("LLM_PROVIDER", "github") == "mistral":
        from langchain_mistralai import ChatMistralAI
        return ChatMistralAI(model=os.getenv("MISTRAL_MODEL", "mistral-small-latest"),
                             temperature=temperature)
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=os.getenv("GITHUB_MODEL", "mistral-ai/mistral-small-2503"),
        base_url=os.getenv("GITHUB_MODELS_URL", "https://models.github.ai/inference"),
        api_key=os.getenv("GITHUB_MODELS_TOKEN"),
        temperature=temperature, max_retries=3)
''', encoding="utf-8")

Path("scripts/check_llm.py").write_text('''"""Teste les embeddings locaux et le LLM : python scripts/check_llm.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from rag.providers import get_embeddings, get_llm  # noqa: E402

emb = get_embeddings()
print("Embeddings OK, dimension :", len(emb.embed_query("concert de jazz")))
print("LLM :", get_llm().invoke("Réponds par un seul mot : bonjour.").content)
''', encoding="utf-8")

Path("scripts/check_env.py").write_text('''"""Vérifie que l'environnement est correctement installé."""
import os
from importlib.metadata import version

import numpy as np
from dotenv import load_dotenv

load_dotenv()

import faiss  # noqa: E402
from langchain_community.vectorstores import FAISS  # noqa: E402,F401

for pkg in ["faiss-cpu", "langchain", "langchain-community", "langchain-huggingface",
            "langchain-openai", "sentence-transformers", "pandas", "fastapi"]:
    print(f"{pkg:24s} {version(pkg)}")

index = faiss.IndexFlatL2(4)
index.add(np.random.rand(10, 4).astype("float32"))
_, ids = index.search(np.random.rand(1, 4).astype("float32"), 3)
print("Faiss OK, voisins :", ids[0])
print("Token GitHub Models présent :", bool(os.getenv("GITHUB_MODELS_TOKEN")))
''', encoding="utf-8")

Path("scripts/search_demo.py").write_text('''"""Test de recherche manuel dans l'index Faiss."""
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
    print("\\n" + q)
    for doc, score in store.similarity_search_with_score(q, k=3):
        m = doc.metadata
        print(f"  {score:.3f} | {m['titre']} | {m['ville']} | {m['date_debut'][:10]}")
''', encoding="utf-8")

rep("rag/chain.py", "from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings\n",
    "from rag.providers import get_embeddings, get_llm\n")
rep("rag/chain.py", '''    embeddings = MistralAIEmbeddings(model="mistral-embed")
    return FAISS.load_local(index_dir, embeddings,''',
    "    return FAISS.load_local(index_dir, get_embeddings(),")
rep("rag/chain.py", '''    return ChatMistralAI(model=os.getenv("MISTRAL_MODEL", "mistral-small-latest"),
                         temperature=0.2)''', "    return get_llm(temperature=0.2)")

rep("scripts/build_index.py", "import argparse\nimport json\n",
    f"import argparse\nimport json\nimport os\nimport sys\nfrom pathlib import Path\n\n{SYSPATH}\n")
rep("scripts/build_index.py", 'EMBEDDING_MODEL = "mistral-embed"\n', "")
rep("scripts/build_index.py", "    from langchain_mistralai import MistralAIEmbeddings\n",
    "    from rag.providers import get_embeddings\n")
rep("scripts/build_index.py", "build_vectorstore(docs, MistralAIEmbeddings(model=EMBEDDING_MODEL))",
    "build_vectorstore(docs, get_embeddings())")
rep("scripts/build_index.py", '"embedding_model": EMBEDDING_MODEL,',
    '"embedding_provider": os.getenv("EMBEDDINGS_PROVIDER", "local"),')

rep("scripts/chat.py", "from rag.chain import get_chain\n",
    f"import sys\nfrom pathlib import Path\n\n{SYSPATH}\n\nfrom rag.chain import get_chain  # noqa: E402\n")
rep("scripts/evaluate_rag.py",
    "from langchain_mistralai import ChatMistralAI\n\nfrom rag.chain import get_chain\n"
    "from rag.evaluation import parse_verdict, retrieval_hit, summarize\n",
    f"\n{SYSPATH}\n\nfrom rag.chain import get_chain  # noqa: E402\n"
    "from rag.evaluation import parse_verdict, retrieval_hit, summarize  # noqa: E402\n"
    "from rag.providers import get_llm  # noqa: E402\n")
rep("scripts/evaluate_rag.py",
    '''    judge = ChatMistralAI(model=os.getenv("MISTRAL_JUDGE_MODEL", "mistral-small-latest"),
                          temperature=0)''', "    judge = get_llm(temperature=0)")
rep("scripts/evaluate_rag.py", '"--sleep", type=float, default=1.0', '"--sleep", type=float, default=8.0')

rep("requirements.txt", "langchain-mistralai\n",
    "langchain-mistralai\nlangchain-huggingface\nlangchain-openai\nsentence-transformers\n")
rep("Dockerfile", "RUN pip install --no-cache-dir -r requirements.txt",
    "RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \\\n"
    " && pip install --no-cache-dir -r requirements.txt")
rep(".github/workflows/ci.yml", "      - run: pip install -r requirements-dev.txt",
    "      - run: pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
    "      - run: pip install -r requirements-dev.txt")
Path(".env.example").write_text('''# --- Génération : gratuit via GitHub Models (modèle Mistral Small) ---
LLM_PROVIDER=github
GITHUB_MODELS_TOKEN=ton_token_github_ici
GITHUB_MODEL=mistral-ai/mistral-small-2503
# --- Embeddings : calculés en local, aucune clé nécessaire ---
EMBEDDINGS_PROVIDER=local
# --- Option payante : API Mistral (LLM_PROVIDER=mistral et/ou EMBEDDINGS_PROVIDER=mistral) ---
# MISTRAL_API_KEY=ta_cle_ici
# MISTRAL_MODEL=mistral-small-latest
# Clé d'administration pour POST /rebuild (python -c "import secrets; print(secrets.token_urlsafe(32))")
REBUILD_API_KEY=une_longue_valeur_aleatoire
''', encoding="utf-8")

readme = Path("README.md")
t = readme.read_text(encoding="utf-8")
t = t.replace("Stack : **LangChain**, **Mistral** (embeddings + génération), **Faiss**, **FastAPI**, **Docker**.",
              "Stack : **LangChain**, **Mistral Small** (génération, via GitHub Models, gratuit), embeddings locaux **multilingual-e5-small**, **Faiss**, **FastAPI**, **Docker**.")
t = t.replace("Prérequis : Python 3.11 ou 3.12, une clé API Mistral.",
              "Prérequis : Python 3.12, un compte GitHub (token GitHub Models). L'API payante de Mistral reste utilisable via `LLM_PROVIDER=mistral` et `EMBEDDINGS_PROVIDER=mistral`.")
t = t.replace("- **`mistral-embed`** pour les vecteurs, **`mistral-small-latest`** pour la génération (modifiable via `MISTRAL_MODEL`).",
              "- **`multilingual-e5-small`** (local, gratuit) pour les vecteurs, **Mistral Small** pour la génération via GitHub Models (limites : 8 000 tokens en entrée, quota quotidien).")
readme.write_text(t, encoding="utf-8")

env = Path(".env")
if env.exists():
    s = env.read_text(encoding="utf-8")
    add = [l for l in ["LLM_PROVIDER=github", "GITHUB_MODELS_TOKEN=", "GITHUB_MODEL=mistral-ai/mistral-small-2503",
                       "EMBEDDINGS_PROVIDER=local"] if l.split("=")[0] + "=" not in s]
    if add:
        env.write_text(s.rstrip("\n") + "\n" + "\n".join(add) + "\n", encoding="utf-8")
print("Correctif appliqué.")
