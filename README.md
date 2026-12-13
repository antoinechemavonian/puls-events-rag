# Puls-Events : assistant RAG de recommandation d'événements culturels

POC d'un chatbot **RAG** (Retrieval-Augmented Generation) qui répond aux questions sur les événements
culturels issus d'OpenAgenda. Stack : **LangChain**, **Faiss**, **FastAPI**, **Docker**, embeddings locaux - **`multilingual-e5-small`** (local, gratuit) pour les vecteurs ; **Nemotron** (version gratuite, via OpenRouter) pour la génération, faute d'accès gratuit à l'API Mistral (erreur 402). Quota gratuit limité (de l'ordre de 50 requêtes par jour).

Principe : la question est vectorisée, Faiss retrouve les événements les plus proches, puis Mistral rédige la
réponse **uniquement à partir de ces événements** (avec lien vers la source). Aucun événement n'est inventé.

## Structure du dépôt

```
api/        API FastAPI (/ask, /rebuild, /health)
rag/        Logique RAG (chaîne LangChain, métriques d'évaluation)
scripts/    Pré-traitement, construction de l'index, chat terminal, évaluation
tests/      Tests unitaires (aucun appel Mistral : faux modèles)
eval/       Jeu de test annoté (eval_set.json) et résultats
data/       raw/ (export OpenAgenda), processed/, index/  -> non versionnés
docs/       Rapport technique et présentation
```

## Installation

Prérequis : Python 3.12 et un compte OpenRouter (clé gratuite). L'API de Mistral, payante, reste utilisable via `LLM_PROVIDER=mistral` et `EMBEDDINGS_PROVIDER=mistral`.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
cp .env.example .env               # puis renseigner GITHUB_MODELS_TOKEN (clé OpenRouter) et REBUILD_API_KEY
python scripts/check_env.py        # vérifie l'installation
python scripts/check_llm.py        # vérifie les embeddings et le modèle
```
## Données

Le fichier d'événements (environ 316 Mo) n'est pas versionné. Pour le télécharger :

```bash
curl -L -f -o data/raw/evenements-publics-openagenda.csv "https://public.opendatasoft.com/api/explore/v2.1/catalog/datasets/evenements-publics-openagenda/exports/csv?use_labels=true&delimiter=%3B"
```

## Reconstruire l'index à partir des données

1. Place l'export OpenAgenda (CSV ou Parquet) dans `data/raw/evenements-publics-openagenda.csv`.
2. Pré-traitement (filtre zone + période, nettoyage, dédoublonnage) :
   ```bash
   python scripts/preprocess.py                                   # Île-de-France par défaut
   python scripts/preprocess.py --zone-col departement --zone Paris   # exemple : Paris seul
   ```
3. Vectorisation et indexation Faiss (appelle l'API Mistral) :
   ```bash
   python scripts/build_index.py --limit 200    # essai rapide
   python scripts/build_index.py                # index complet -> data/index/
   ```

La règle « moins d'un an » est calculée à partir de la date de dernière mise à jour du fichier
(affichée par `preprocess.py`), l'option `--ref-date` permet de la forcer.

## Utiliser le chatbot

```bash
python scripts/search_demo.py        # test de la recherche vectorielle seule
python scripts/chat.py --demo        # scénarios de robustesse (nominal, vague, hors périmètre, injection)
python scripts/chat.py               # mode interactif
```

## API REST

```bash
uvicorn api.main:app --port 8000
```
Documentation Swagger : http://127.0.0.1:8000/docs

| Route | Rôle |
|---|---|
| `POST /ask` | `{"question": "..."}` -> réponse générée + sources |
| `POST /rebuild` | Reconstruit l'index en tâche de fond. Protégé : en-tête `X-API-Key` = `REBUILD_API_KEY` |
| `GET /rebuild/status` | État de la reconstruction |
| `GET /health` | État du service et de l'index |

```bash
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Quels concerts de jazz puis-je voir prochainement ?"}'
python scripts/api_test.py           # test fonctionnel du serveur lancé
```

## Docker

L'image contient le code uniquement. `data/` est monté en volume, les clés viennent du `.env`.
Prérequis : l'index existe dans `data/index/`.

```bash
docker compose up --build
python scripts/api_test.py
```

## Tests et évaluation

```bash
python -m pytest -v                  # tests unitaires (aussi lancés par GitHub Actions)

python scripts/make_eval_set.py      # génère un brouillon de jeu annoté -> eval/eval_set.json (à relire et enrichir)
python scripts/evaluate_rag.py       # évalue : taux de récupération + verdict d'un LLM juge
```

Métriques : taux de récupération (l'événement attendu est dans les sources), verdict
correcte / partielle / incorrecte d'un LLM juge comparé à la réponse annotée, et score global
(correctes + 0,5 x partielles) / questions jugées. Résultats détaillés dans `eval/results.json`.

## Choix techniques

- **Chunks de 800 caractères, chevauchement 100**, avec un en-tête titre / lieu / dates répété dans chaque chunk.
- **Faiss exact (`IndexFlatL2`) sur vecteurs normalisés** : volume modeste, recherche instantanée et sans perte.
  Un index approximatif (HNSW, IVF) serait utile au-delà de quelques centaines de milliers de vecteurs.
- **`multilingual-e5-small`** (local, gratuit) pour les vecteurs, **Mistral Small** pour la génération via GitHub Models (limites : 8 000 tokens en entrée, quota quotidien).
- Seuls les événements non terminés à la date de référence sont proposés ; un seul résultat par événement.
- Prompt strict : réponses limitées aux événements trouvés, refus des questions hors périmètre.

## Limites et pistes d'amélioration

- Chaque question appelle l'API Mistral : connexion Internet et crédits nécessaires.
- Pas d'historique de conversation (hors périmètre du POC), pas d'authentification ni de limitation de débit sur `/ask`.
- Données figées à la date de l'export : mise à jour via `/rebuild`, à planifier en production.
- Pistes : filtres explicites par date et lieu, index approximatif, cache, modèle hébergé en local, déploiement cloud.

  ## Documentation

Rapport technique et présentation : dossier `docs/`.
