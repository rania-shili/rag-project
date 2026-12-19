"""Étape 3 : chunking (LangChain Text Splitters) et métadonnées."""
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_SIZE, CHUNK_OVERLAP


def split_documents(pages):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for p in pages:
        for j, piece in enumerate(splitter.split_text(p["text"])):
            chunks.append({
                "id": f'{p["source"]}_p{p["page"]}_c{j}',
                "text": piece,
                "metadata": {"source": p["source"], "page": p["page"], "chunk_id": j},
            })
    return chunks
