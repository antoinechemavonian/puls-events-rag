"""Fournisseurs d'embeddings et de LLM : gratuits par défaut, API Mistral en option."""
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
