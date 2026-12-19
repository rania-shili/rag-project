# Assistant documentaire intelligent (RAG)

Mini-projet RAG - Module *Prompt Engineering & Agentic IA*, 5ème année Génie Informatique DS,
Dr Ing Rihab Laajili, AU 2026/2027.

**Membres du groupe :** Rania Shili, _(autres membres)_

Application Python de question-réponse fondée sur le **Retrieval-Augmented Generation** :
elle répond à partir d'un corpus de documents (PDF), cite ses sources (document + page),
permet d'afficher les chunks récupérés (mode diagnostic), signale l'insuffisance d'information
et conserve l'historique des échanges pendant la session.

## Thématique et corpus

3 PDF publics du Conseil de l'Europe / INPDP sur la protection des données de santé en Tunisie
(52 pages). Voir [`data/SOURCES.md`](data/SOURCES.md) pour les URL d'origine et la licence.
Si un fichier n'est pas hébergé dans le dépôt, renseignez son URL dans `data/sources.json`
puis lancez `python scripts/download_corpus.py`.

## Pipeline RAG et fichiers correspondants

| Étape | Fichier | Fonction |
|---|---|---|
| 1. Loading | `src/loader.py` | `load_documents()`, `document_stats()` |
| 2. Parsing & Preprocessing | `src/loader.py`, `src/preprocess.py` | `load_documents()` (PyMuPDF), `clean_text()` |
| 3. Chunking & Metadata | `src/chunker.py` | `split_documents()` (RecursiveCharacterTextSplitter) |
| 4. Embeddings | `src/embedder.py` | `embed_texts()` (multilingual-e5-small, 384 dim) |
| 5. Indexing & Storage | `src/vectorstore.py`, `ingest.py` | `build_index()` (ChromaDB, HNSW cosinus) |
| 6. Retrieval | `src/retriever.py` | `retrieve()` (Top-k + chunk voisin) |
| 7. Context Augmentation | `src/generator.py` | `build_prompt()` |
| 8. Answer Generation | `src/generator.py` | `generate_answer()` (Groq / Ollama) |
| Interface | `app.py` | Streamlit |

## Choix techniques

- **Chunk voisin** : le découpage sépare parfois une question du document de sa réponse. Pour chaque
  chunk retrouvé, on ajoute aussi le chunk qui le suit dans la page (sa distance cosinus est recalculée).
- **Information insuffisante** : deux garde-fous (seuil de distance, puis consigne de refus dans le prompt).

- **PyMuPDF** : extraction rapide et fiable du texte des PDF, avec numéro de page.
- **LangChain Text Splitters** : découpage récursif (paragraphes, puis phrases) avec chevauchement.
- **Sentence Transformers `intfloat/multilingual-e5-small`** : multilingue (FR/EN), léger, 384 dimensions.
- **ChromaDB** : vector store local persistant, aucune infrastructure à installer.
- **Groq API** (ou **Ollama** en local) : génération du texte. La clé API est lue dans `.env`.

## Installation

```bash
git clone <URL_DU_DEPOT>   # à remplacer par le lien GitHub du groupe
cd rag-project
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # puis renseigner GROQ_API_KEY dans .env
```

Option sans clé : installer [Ollama](https://ollama.com), faire `ollama pull llama3.2`
et mettre `LLM_PROVIDER=ollama` dans `.env`.

## Lancement

```bash
python ingest.py        # étapes 1 à 5 : construit l'index (affiche docs, chunks, nb de vecteurs)
streamlit run app.py    # interface de question-réponse
```

## Tests (T1 à T5)

```bash
python tests.py                    # écrit results/tests_results.md
```

## Paramètres (`config.py`)

| Paramètre | Valeur |
|---|---|
| chunk_size / chunk_overlap | 800 / 150 caractères |
| Top-k | 6 (+ le chunk qui suit chacun des résultats) |
| Seuil de distance cosinus | 0.30 (au-delà, le chunk est écarté) |

## Sécurité

Aucune clé API dans le dépôt : `.env` est ignoré par git (voir `.gitignore`).
