from __future__ import annotations

from functools import lru_cache
from typing import Sequence
from PIL import Image
from sentence_transformers import SentenceTransformer

TEXT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CLIP_MODEL_NAME = "clip-ViT-B-32"

@lru_cache(maxsize=1)
def text_model() -> SentenceTransformer:
    return SentenceTransformer(TEXT_MODEL_NAME)

@lru_cache(maxsize=1)
def clip_model() -> SentenceTransformer:
    return SentenceTransformer(CLIP_MODEL_NAME)

def embed_text(text: str) -> list[float]:
    if not text or not text.strip():
        return [0.0] * 384
    return text_model().encode(text, normalize_embeddings=True).astype(float).tolist()

def embed_texts(texts: Sequence[str], batch_size: int = 32) -> list[list[float]]:
    if not texts:
        return []
    values = [str(t or "") for t in texts]
    vectors = text_model().encode(values, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    return [v.astype(float).tolist() for v in vectors]

def embed_clip_text(text: str) -> list[float]:
    vector = clip_model().encode(str(text), normalize_embeddings=True)
    return vector.astype(float).tolist()

def embed_clip_image(image: Image.Image) -> list[float]:
    vector = clip_model().encode(image.convert("RGB"), normalize_embeddings=True)
    return vector.astype(float).tolist()
