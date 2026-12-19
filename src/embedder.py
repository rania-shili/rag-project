"""Étape 4 : calcul des embeddings (Sentence Transformers, multilingual-e5-small)."""
from sentence_transformers import SentenceTransformer

from config import EMBED_MODEL

_model = None


def get_embedder():
    global _model
    if _model is None:
        try:
            _model = SentenceTransformer(EMBED_MODEL, local_files_only=True)
        except Exception:                       # modèle pas encore téléchargé
            _model = SentenceTransformer(EMBED_MODEL)
    return _model


def embed_texts(texts, is_query: bool = False, batch_size: int = 32):
    """E5 exige les préfixes « query: » / « passage: »."""
    prefix = "query: " if is_query else "passage: "
    vectors = get_embedder().encode(
        [prefix + t for t in texts],
        normalize_embeddings=True,
        batch_size=batch_size,
        show_progress_bar=False,
    )
    return vectors.tolist()
