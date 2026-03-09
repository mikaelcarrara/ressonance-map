import chromadb
import time
import uuid

_client = chromadb.PersistentClient(path="./chroma_db")
_collection = _client.get_or_create_collection(
    name="fragments",
    metadata={"hnsw:space": "cosine"}
)

def seed_corpus(embed_fn):
    from corpus import CORPUS
    existing = set(_collection.get()["ids"])
    ts_bucket = int(time.time() // 3600)
    for i, item in enumerate(CORPUS):
        item_id = f"seed_{i}"
        if item_id in existing:
            continue
        vec = embed_fn(item["text"])
        _collection.add(
            ids=[item_id],
            embeddings=[vec],
            metadatas=[{
                "theme":     item["theme"],
                "emotion":   item["emotion"],
                "color":     item["color"],
                "frag":      item["text"],
                "ts_bucket": ts_bucket,
            }]
        )
    print(f"Corpus: {_collection.count()} fragmentos no banco.")

def find_similar(vector: list[float], top_k: int = 10) -> list[dict]:
    results = _collection.query(
        query_embeddings=[vector],
        n_results=min(top_k, _collection.count()),
        include=["metadatas", "distances"]
    )
    items = []
    for meta, dist in zip(results["metadatas"][0], results["distances"][0]):
        similarity = 1 - (dist / 2)
        items.append({ **meta, "similarity": similarity })
    return items

def store_anonymous(vector: list[float], theme: str, emotion: str, color: str, frag: str):
    ts_bucket = int(time.time() // 3600)
    _collection.add(
        ids=[f"user_{uuid.uuid4().hex[:8]}_{ts_bucket}"],
        embeddings=[vector],
        metadatas=[{
            "theme":     theme,
            "emotion":   emotion,
            "color":     color,
            "frag":      frag,
            "ts_bucket": ts_bucket,
        }]
    )

def count_recent(hours: int = 24) -> int:
    ts_min = int(time.time() // 3600) - hours
    results = _collection.get(where={"ts_bucket": {"$gte": ts_min}})
    return len(results["ids"])

