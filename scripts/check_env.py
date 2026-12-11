"""Vérifie que l'environnement est correctement installé."""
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
