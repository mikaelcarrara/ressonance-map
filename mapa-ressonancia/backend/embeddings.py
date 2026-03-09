from sentence_transformers import SentenceTransformer
from functools import lru_cache

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)

def embed(text: str) -> list[float]:
    model = get_model()
    vector = model.encode(text[:512], normalize_embeddings=True)
    return vector.tolist()

