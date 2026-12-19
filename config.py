"""Paramètres centraux du projet RAG."""
import os
from dotenv import load_dotenv

load_dotenv()

# --- Corpus et stockage ---
DATA_DIR = "data"
CHROMA_DIR = "chroma_db"
COLLECTION = "rag_docs"

# --- Chunking (unité : caractères) ---
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# --- Embeddings (dimension 384, multilingue FR/EN) ---
EMBED_MODEL = "intfloat/multilingual-e5-small"
EMBED_DIM = 384

# --- Retrieval ---
TOP_K = 6
# Ajoute aussi le chunk qui suit chaque résultat (une question et sa réponse sont souvent coupées en deux)
WITH_NEIGHBORS = True
# Distance cosinus maximale (0 = identique, 1 = orthogonal). À calibrer avec tests.py
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "0.30"))

# --- LLM ---
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")          # "groq" ou "ollama"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
TEMPERATURE = 0.0
