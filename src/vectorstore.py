"""Étape 5 : indexation et stockage des vecteurs (ChromaDB, index HNSW, distance cosinus)."""
import chromadb

from config import CHROMA_DIR, COLLECTION
from src.embedder import embed_texts


def _client():
    return chromadb.PersistentClient(path=CHROMA_DIR)


def get_collection():
    return _client().get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def build_index(chunks, batch=64):
    client = _client()
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        texts = [c["text"] for c in part]
        col.add(ids=[c["id"] for c in part],
                documents=texts,
                embeddings=embed_texts(texts),
                metadatas=[c["metadata"] for c in part])
    return col
