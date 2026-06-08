from sentence_transformers import SentenceTransformer
from settings import EMBED_MODEL_NAME

# Loaded once at first call — ~80 MB model, too expensive to reload per request
_model: SentenceTransformer | None = None


def get_embed_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL_NAME)
    return _model


def embed(text: str) -> list[float]:
    """Encode text to a 384-dim float vector using the local sentence transformer."""
    return get_embed_model().encode(text).tolist()
