from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from schema import ResonateRequest, ResonateResponse, ResonanceNode
from embeddings import embed, get_model
from store import find_similar, store_anonymous, count_recent, seed_corpus
from classifier import build_nodes, collective_tone

@asynccontextmanager
async def lifespan(app: FastAPI):
    get_model()
    seed_corpus(embed)
    yield

app = FastAPI(title="Mapa de Ressonância", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

@app.post("/resonate", response_model=ResonateResponse)
async def resonate(req: ResonateRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "Pensamento vazio.")
    if len(text) > 500:
        raise HTTPException(400, "Pensamento muito longo.")
    vector = embed(text)
    similar = find_similar(vector, top_k=12)
    if not similar:
        raise HTTPException(500, "Corpus vazio.")
    nodes = build_nodes(similar)
    tone = collective_tone(nodes)
    if nodes:
        top = nodes[0]
        store_anonymous(vector, top["theme"], top["emotion"], top["color"], top["frag"])
    count = count_recent(hours=24)
    return ResonateResponse(
        nodes=[ResonanceNode(**n) for n in nodes],
        count=count,
        tone=tone,
        themes=[n["theme"] for n in nodes[:3]],
        tags=list({n["emotion"] for n in nodes})[:3],
    )

@app.get("/health")
def health():
    from store import _collection
    return { "status": "ok", "fragments": _collection.count() }

