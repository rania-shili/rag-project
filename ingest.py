"""Pipeline d'indexation (étapes 1 à 5). Usage : python ingest.py

Affiche des sorties lisibles pour les captures de la fiche-réponse.
"""
from config import CHUNK_SIZE, CHUNK_OVERLAP, EMBED_MODEL, EMBED_DIM
from src.loader import document_stats, load_documents
from src.chunker import split_documents
from src.vectorstore import build_index


def main():
    print("=== 1. Documents chargés ===")
    stats = document_stats()
    if not stats:
        raise SystemExit("Aucun document dans data/. Ajoutez vos PDF (voir data/SOURCES.md).")
    for s in stats:
        print(f"- {s['document']} | {s['format']} | {s['pages']} pages | {s['taille_ko']} Ko")
    total = sum(s["pages"] for s in stats if isinstance(s["pages"], int))
    print(f"Total : {len(stats)} documents, {total} pages")

    print("\n=== 2. Extraction / prétraitement ===")
    pages = load_documents()
    print(f"Pages avec texte extrait : {len(pages)}")
    p = pages[min(10, len(pages) - 1)]          # une vraie page de contenu (pas les mentions légales)
    print(f"Extrait ({p['source']}, p.{p['page']}) :\n{p['text'][:600]}\n[...]")

    print("\n=== 3. Chunking ===")
    chunks = split_documents(pages)
    print(f"chunk_size={CHUNK_SIZE} | chunk_overlap={CHUNK_OVERLAP} | unité=caractères | "
          f"total chunks={len(chunks)}")
    mid = len(chunks) // 2
    for c in chunks[mid:mid + 2]:               # 2 chunks de contenu, au milieu du corpus
        print(f"\n--- chunk {c['id']} ---\nMétadonnées : {c['metadata']}\n{c['text']}")

    print("\n=== 4-5. Embeddings et indexation ===")
    col = build_index(chunks)
    print(f"Modèle : {EMBED_MODEL} | dimension : {EMBED_DIM}")
    print("Vector store : ChromaDB (index HNSW, distance cosinus)")
    print(f"Vecteurs indexés : {col.count()}")


if __name__ == "__main__":
    main()