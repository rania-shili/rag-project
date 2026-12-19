"""Étape 6 : vectorisation de la question et recherche des Top-k chunks."""
import numpy as np

from config import TOP_K, WITH_NEIGHBORS
from src.embedder import embed_texts
from src.vectorstore import get_collection


def _chunk_id(source, page, chunk_id):
    return f"{source}_p{page}_c{chunk_id}"


def retrieve(question: str, k: int = TOP_K, with_neighbors: bool = WITH_NEIGHBORS):
    """Retourne les k chunks les plus proches, puis (option) le chunk suivant de chacun.

    Le découpage coupe parfois juste après une question du document : la réponse est
    alors dans le chunk suivant. On le récupère aussi, avec sa vraie distance cosinus.
    """
    col = get_collection()
    if col.count() == 0:
        raise RuntimeError("Index vide : lancez d'abord `python ingest.py`.")

    q_emb = embed_texts([question], is_query=True)
    res = col.query(query_embeddings=q_emb, n_results=min(k, col.count()))
    results = [
        {"text": doc, "source": meta["source"], "page": meta["page"],
         "chunk_id": meta["chunk_id"], "distance": float(dist), "neighbor": False}
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]
    if not with_neighbors:
        return results

    found = {_chunk_id(r["source"], r["page"], r["chunk_id"]) for r in results}
    wanted = []
    for r in results:
        cid = _chunk_id(r["source"], r["page"], r["chunk_id"] + 1)
        if cid not in found and cid not in wanted:
            wanted.append(cid)
    if wanted:
        got = col.get(ids=wanted, include=["documents", "metadatas", "embeddings"])
        q_vec = np.array(q_emb[0])
        for doc, meta, emb in zip(got["documents"], got["metadatas"], got["embeddings"]):
            dist = 1.0 - float(np.dot(q_vec, np.array(emb)))   # vecteurs normalisés
            results.append({"text": doc, "source": meta["source"], "page": meta["page"],
                            "chunk_id": meta["chunk_id"], "distance": dist, "neighbor": True})
    return sorted(results, key=lambda c: c["distance"])
