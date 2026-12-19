"""Étapes 1 et 2 : chargement des fichiers et extraction du texte (PyMuPDF)."""
import os
import pymupdf as fitz  # PyMuPDF 

from config import DATA_DIR
from src.preprocess import clean_text


def list_documents(data_dir: str = DATA_DIR):
    return sorted(f for f in os.listdir(data_dir)
                  if f.lower().endswith((".pdf", ".txt", ".md")) and f != "SOURCES.md")


def load_documents(data_dir: str = DATA_DIR):
    """Retourne une liste de pages : {"text", "source", "page"}."""
    pages = []
    for fname in list_documents(data_dir):
        path = os.path.join(data_dir, fname)
        if fname.lower().endswith(".pdf"):
            with fitz.open(path) as doc:
                for i, page in enumerate(doc, start=1):
                    text = clean_text(page.get_text())
                    if text:
                        pages.append({"text": text, "source": fname, "page": i})
        else:
            with open(path, encoding="utf-8") as f:
                text = clean_text(f.read())
            if text:
                pages.append({"text": text, "source": fname, "page": 1})
    return pages


def document_stats(data_dir: str = DATA_DIR):
    """Nom, format, nombre de pages et taille de chaque document (tableau Q2)."""
    stats = []
    for fname in list_documents(data_dir):
        path = os.path.join(data_dir, fname)
        n_pages = "-"
        if fname.lower().endswith(".pdf"):
            with fitz.open(path) as doc:
                n_pages = len(doc)
        stats.append({"document": fname, "format": fname.rsplit(".", 1)[-1].upper(),
                      "pages": n_pages, "taille_ko": round(os.path.getsize(path) / 1024, 1)})
    return stats
