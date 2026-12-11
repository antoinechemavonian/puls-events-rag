"""Teste les embeddings locaux et le LLM : python scripts/check_llm.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from rag.providers import get_embeddings, get_llm  # noqa: E402

emb = get_embeddings()
print("Embeddings OK, dimension :", len(emb.embed_query("concert de jazz")))
print("LLM :", get_llm().invoke("Réponds par un seul mot : bonjour.").content)
