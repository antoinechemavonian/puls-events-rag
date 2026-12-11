"""API REST du système RAG Puls-Events (la logique RAG vit dans rag/chain.py)."""
import logging
import os
import secrets
import subprocess
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, field_validator

from rag.chain import get_chain

load_dotenv()
logger = logging.getLogger("puls-events-api")
ROOT = Path(__file__).resolve().parent.parent

rebuild_lock = threading.Lock()
rebuild_state = {"status": "idle", "detail": ""}


def load_chain():
    try:
        return get_chain()
    except Exception:
        logger.exception("Index indisponible : lancer scripts/build_index.py ou POST /rebuild")
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.chain = load_chain()   # chargé une seule fois
    yield


app = FastAPI(
    title="Puls-Events RAG API",
    version="1.0.0",
    description="Assistant de recommandation d'événements culturels (RAG : LangChain, Faiss, embeddings locaux).",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str = Field(..., max_length=500,
                          examples=["Quels concerts de jazz puis-je voir prochainement ?"])

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("La question ne peut pas être vide")
        return v


class Source(BaseModel):
    titre: str
    url: str
    ville: str
    date_debut: str
    date_fin: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


def require_admin_key(x_api_key: str | None = Header(default=None)):
    expected = os.getenv("REBUILD_API_KEY")
    if not expected:
        raise HTTPException(503, "Endpoint désactivé : REBUILD_API_KEY non défini")
    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(401, "Clé d'administration invalide")


@app.get("/health", summary="État du service")
def health():
    """Indique si l'index est chargé et l'état de la dernière reconstruction."""
    return {"status": "ok" if app.state.chain else "index_missing",
            "rebuild": rebuild_state["status"]}


@app.post("/ask", response_model=AskResponse, summary="Poser une question")
def ask(req: AskRequest):
    """Reçoit une question en français, renvoie une réponse générée à partir des
    événements indexés, ainsi que la liste des événements sources."""
    chain = app.state.chain
    if chain is None:
        raise HTTPException(503, "Index vectoriel indisponible. Reconstruire l'index.")
    try:
        return chain.invoke(req.question)
    except Exception:
        logger.exception("Erreur pendant la génération de la réponse")
        raise HTTPException(502, "Erreur du service de génération. Réessayez plus tard.")


def run_rebuild():
    try:
        for script in ("scripts/preprocess.py", "scripts/build_index.py"):
            subprocess.run([sys.executable, script], cwd=ROOT, check=True,
                           capture_output=True, text=True)
        app.state.chain = load_chain()
        rebuild_state.update(status="done", detail="")
    except subprocess.CalledProcessError as e:
        logger.error("Échec de %s : %s", e.cmd[-1], (e.stderr or "")[-500:])
        rebuild_state.update(status="failed", detail="Voir les logs du serveur")
    finally:
        rebuild_lock.release()


@app.post("/rebuild", status_code=202, dependencies=[Depends(require_admin_key)],
          summary="Reconstruire l'index vectoriel (protégé)")
def rebuild(background_tasks: BackgroundTasks):
    """Relance le pré-traitement et l'indexation en tâche de fond, puis recharge
    la chaîne. Nécessite l'en-tête `X-API-Key`. Opération longue et payante (Mistral)."""
    if not rebuild_lock.acquire(blocking=False):
        raise HTTPException(409, "Une reconstruction est déjà en cours")
    rebuild_state.update(status="running", detail="")
    background_tasks.add_task(run_rebuild)
    return {"status": "running"}


@app.get("/rebuild/status", summary="Suivre la reconstruction")
def rebuild_status():
    return rebuild_state
