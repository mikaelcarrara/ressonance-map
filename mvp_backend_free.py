# mapa_ressonancia_free/
# ├── main.py          ← FastAPI app
# ├── embeddings.py    ← sentence-transformers (local, gratuito)
# ├── store.py         ← Chroma (banco vetorial local, gratuito)
# ├── classifier.py    ← theme + emotion
# ├── corpus.py        ← seed corpus em português
# └── schema.py        ← pydantic models
#
# Stack 100% gratuita:
#   Embeddings  → sentence-transformers (roda na CPU, sem API key)
#   Banco       → ChromaDB (arquivo local, sem Postgres, sem Docker)
#   API         → FastAPI + uvicorn
#   Hosting     → Render.com free tier (512MB RAM — suficiente)
#   Frontend    → Vercel / Netlify (gratuito)
#
# pip install fastapi uvicorn sentence-transformers chromadb


# ─────────────────────────────────────────
# schema.py
# ─────────────────────────────────────────
from pydantic import BaseModel
from typing import List

class ResonateRequest(BaseModel):
    text: str

class ResonanceNode(BaseModel):
    id: str
    similarity: int        # 0–100
    theme: str
    emotion: str
    color: str
    frag: str

class ResonateResponse(BaseModel):
    nodes: List[ResonanceNode]
    count: int
    tone: str
    themes: List[str]
    tags: List[str]


# ─────────────────────────────────────────
# embeddings.py
# Modelo multilingual gratuito, roda local.
# ~120MB no primeiro download, depois fica em cache.
# Funciona bem em português, inglês, espanhol e +50 idiomas.
# ─────────────────────────────────────────
from sentence_transformers import SentenceTransformer
from functools import lru_cache

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """Carrega o modelo uma vez e reutiliza."""
    return SentenceTransformer(MODEL_NAME)

def embed(text: str) -> list[float]:
    """
    Transforma texto em vetor de 384 dimensões.
    Roda na CPU, ~20ms por chamada.
    Texto nunca sai da máquina.
    """
    model = get_model()
    vector = model.encode(text[:512], normalize_embeddings=True)
    return vector.tolist()


# ─────────────────────────────────────────
# corpus.py
# Fragmentos anônimos que seed o banco.
# Em produção cresce com vetores de usuários reais.
# ─────────────────────────────────────────

CORPUS = [
    # conflito / guerra
    { "text": "Penso nas famílias que nunca mais se reunirão.",
      "theme": "perda e luto",          "emotion": "luto",        "color": "#7eb8f7" },
    { "text": "Nada parece estar fora do alcance da violência.",
      "theme": "sobrevivência humana",  "emotion": "medo",        "color": "#a78bfa" },
    { "text": "Como o mundo ainda tolera isso?",
      "theme": "poder e violência",     "emotion": "raiva",       "color": "#f59e6b" },
    { "text": "Quero agir mas não sei como.",
      "theme": "impotência",            "emotion": "paralisia",   "color": "#34d399" },
    { "text": "Penso nas crianças que crescem sem saber o que é paz.",
      "theme": "perda e luto",          "emotion": "luto",        "color": "#7eb8f7" },

    # amor / conexão
    { "text": "Às vezes amor é só querer que a pessoa esteja bem.",
      "theme": "conexão humana",        "emotion": "ternura",     "color": "#f59e6b" },
    { "text": "Amar é aceitar que pode doer.",
      "theme": "vulnerabilidade",       "emotion": "medo",        "color": "#a78bfa" },
    { "text": "Existe uma pessoa que me lembra que vale a pena.",
      "theme": "gratidão",              "emotion": "presença",    "color": "#34d399" },
    { "text": "Saudade é amor sem lugar para ir.",
      "theme": "perda",                 "emotion": "saudade",     "color": "#f472b6" },
    { "text": "Aprendi a dizer o que sinto antes que seja tarde.",
      "theme": "conexão humana",        "emotion": "coragem",     "color": "#f59e6b" },

    # futuro / incerteza
    { "text": "O futuro ainda não está escrito — isso me assusta e me liberta.",
      "theme": "incerteza criativa",    "emotion": "ambivalência","color": "#a78bfa" },
    { "text": "IA vai mudar o que significa trabalhar.",
      "theme": "tecnologia e vida",     "emotion": "curiosidade", "color": "#7eb8f7" },
    { "text": "Preciso construir algo que dure além de mim.",
      "theme": "legado",                "emotion": "urgência",    "color": "#34d399" },
    { "text": "Às vezes o futuro parece uma parede.",
      "theme": "ansiedade",             "emotion": "paralisia",   "color": "#f59e6b" },
    { "text": "Imaginar já é um ato de resistência.",
      "theme": "esperança",             "emotion": "coragem",     "color": "#34d399" },

    # morte / finitude
    { "text": "Saber que vou morrer me faz querer viver mais.",
      "theme": "finitude",              "emotion": "urgência",    "color": "#a78bfa" },
    { "text": "Existe alguém que perdi e que ainda carrego.",
      "theme": "legado e memória",      "emotion": "saudade",     "color": "#7eb8f7" },
    { "text": "O que quero deixar quando não estiver mais aqui?",
      "theme": "sentido",               "emotion": "busca",       "color": "#34d399" },
    { "text": "Há algo de bonito em ser passageiro.",
      "theme": "finitude",              "emotion": "beleza",      "color": "#f472b6" },

    # medo / ansiedade
    { "text": "Fico revisando os mesmos cenários na cabeça.",
      "theme": "ansiedade",             "emotion": "ruminação",   "color": "#f59e6b" },
    { "text": "Às vezes o medo me imobiliza mais que o perigo real.",
      "theme": "paralisia",             "emotion": "medo",        "color": "#a78bfa" },
    { "text": "Tenho medo de perder quem eu amo.",
      "theme": "vulnerabilidade",       "emotion": "medo",        "color": "#7eb8f7" },
    { "text": "O medo não desaparece, mas dá para continuar mesmo assim.",
      "theme": "coragem",               "emotion": "resiliência", "color": "#34d399" },

    # esperança
    { "text": "Algo em mim ainda acredita que as coisas podem melhorar.",
      "theme": "possibilidade",         "emotion": "esperança",   "color": "#34d399" },
    { "text": "Cada manhã é uma chance de começar diferente.",
      "theme": "recomeço",              "emotion": "renovação",   "color": "#7eb8f7" },
    { "text": "Existe muita bondade invisível no mundo.",
      "theme": "fé no humano",          "emotion": "gratidão",    "color": "#f59e6b" },

    # solidão / pertencimento
    { "text": "Posso estar rodeado de pessoas e me sentir invisível.",
      "theme": "invisibilidade",        "emotion": "isolamento",  "color": "#a78bfa" },
    { "text": "Há alguém por aí pensando a mesma coisa agora.",
      "theme": "pertencimento",         "emotion": "esperança",   "color": "#34d399" },
    { "text": "Quero ser visto sem precisar me explicar.",
      "theme": "pertencimento",         "emotion": "saudade",     "color": "#f472b6" },

    # trabalho / propósito
    { "text": "Busco um trabalho que trate pessoas como pessoas.",
      "theme": "propósito",             "emotion": "busca",       "color": "#7eb8f7" },
    { "text": "Esgotamento não é fraqueza — é sinal de que me importo.",
      "theme": "esgotamento",           "emotion": "exaustão",    "color": "#f59e6b" },
    { "text": "Não sei se o que faço importa.",
      "theme": "sentido",               "emotion": "dúvida",      "color": "#a78bfa" },
]


# ─────────────────────────────────────────
# store.py — ChromaDB
# Arquivo local, zero configuração.
# Persiste em ./chroma_db/
# ─────────────────────────────────────────
import chromadb
from chromadb.config import Settings
import time
import uuid

# Persiste no disco — sobrevive a restarts
_client = chromadb.PersistentClient(path="./chroma_db")
_collection = _client.get_or_create_collection(
    name="fragments",
    metadata={"hnsw:space": "cosine"}   # busca por cosine similarity
)

def seed_corpus(embed_fn):
    """
    Popula o banco com o corpus inicial.
    Seguro rodar múltiplas vezes — checa duplicatas por ID.
    """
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
    """Retorna os top_k fragmentos mais próximos."""
    results = _collection.query(
        query_embeddings=[vector],
        n_results=min(top_k, _collection.count()),
        include=["metadatas", "distances"]
    )
    items = []
    for meta, dist in zip(results["metadatas"][0], results["distances"][0]):
        # Chroma retorna distância cosine (0=idêntico, 2=oposto)
        # Converte para similaridade 0–1
        similarity = 1 - (dist / 2)
        items.append({ **meta, "similarity": similarity })
    return items

def store_anonymous(vector: list[float], theme: str, emotion: str, color: str, frag: str):
    """
    Armazena vetor do usuário — sem texto original, sem ID pessoal.
    O frag armazenado é o fragmento do corpus mais próximo, não o texto digitado.
    """
    ts_bucket = int(time.time() // 3600)
    _collection.add(
        ids=[f"user_{uuid.uuid4().hex[:8]}_{ts_bucket}"],
        embeddings=[vector],
        metadatas=[{
            "theme":     theme,
            "emotion":   emotion,
            "color":     color,
            "frag":      frag,       # fragmento do corpus, não o texto original
            "ts_bucket": ts_bucket,
        }]
    )

def count_recent(hours: int = 24) -> int:
    """Conta entradas nas últimas N horas."""
    ts_min = int(time.time() // 3600) - hours
    results = _collection.get(where={"ts_bucket": {"$gte": ts_min}})
    return len(results["ids"])


# ─────────────────────────────────────────
# classifier.py
# ─────────────────────────────────────────

NODE_COLORS = ["#7eb8f7", "#a78bfa", "#f59e6b", "#34d399", "#f472b6"]

TONE_MAP = [
    ({"luto", "medo", "raiva"},           "angústia coletiva"),
    ({"ternura", "saudade", "presença"},  "vulnerabilidade serena"),
    ({"busca", "ambivalência", "dúvida"}, "ansiedade esperançosa"),
    ({"urgência", "beleza", "renovação"}, "contemplação profunda"),
    ({"esperança", "gratidão", "coragem"},"leveza cautelosa"),
    ({"isolamento", "ruminação"},         "solidão silenciosa"),
    ({"resiliência", "renovação"},        "força tranquila"),
]

def build_nodes(similar: list[dict]) -> list[dict]:
    """Agrupa fragmentos similares em 3–5 nós temáticos."""
    # Agrupa por tema, mantendo o mais similar de cada grupo
    groups: dict[str, list] = {}
    for item in similar:
        t = item["theme"]
        if t not in groups:
            groups[t] = []
        groups[t].append(item)

    # Ordena grupos pelo maior similarity médio
    ranked = sorted(
        groups.items(),
        key=lambda x: sum(i["similarity"] for i in x[1]) / len(x[1]),
        reverse=True
    )

    nodes = []
    for i, (theme, items) in enumerate(ranked[:5]):
        avg_sim  = sum(x["similarity"] for x in items) / len(items)
        sim_pct  = max(30, min(99, int(avg_sim * 100)))
        best     = max(items, key=lambda x: x["similarity"])

        nodes.append({
            "id":         chr(65 + i),
            "similarity": sim_pct,
            "theme":      theme,
            "emotion":    best["emotion"],
            "color":      NODE_COLORS[i],
            "frag":       best["frag"],
        })

    return nodes

def collective_tone(nodes: list[dict]) -> str:
    """Deriva tom emocional coletivo a partir das emoções presentes."""
    emotions = {n["emotion"] for n in nodes}
    for emotion_set, tone in TONE_MAP:
        if emotions & emotion_set:   # interseção
            return tone
    return "contemplação silenciosa"


# ─────────────────────────────────────────
# main.py — FastAPI
# ─────────────────────────────────────────
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from schema import ResonateRequest, ResonateResponse, ResonanceNode
from embeddings import embed, get_model
from store import find_similar, store_anonymous, count_recent, seed_corpus
from classifier import build_nodes, collective_tone

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Carrega modelo + seed corpus na inicialização
    print("Carregando modelo de embeddings...")
    get_model()                    # aquece o modelo
    seed_corpus(embed)             # popula corpus se vazio
    print("Pronto.")
    yield

app = FastAPI(title="Mapa de Ressonância", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],           # em produção: seu domínio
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

    # 1. Embedding local — texto não sai da máquina
    vector = embed(text)

    # 2. Busca fragmentos similares
    similar = find_similar(vector, top_k=12)
    if not similar:
        raise HTTPException(500, "Corpus vazio.")

    # 3. Agrupa em nós
    nodes = build_nodes(similar)

    # 4. Tom coletivo
    tone = collective_tone(nodes)

    # 5. Armazena vetor anonimamente (sem o texto original)
    if nodes:
        top = nodes[0]
        store_anonymous(vector, top["theme"], top["emotion"], top["color"], top["frag"])

    # 6. Contagem de mentes ressonando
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


# ─────────────────────────────────────────
# COMO RODAR (do zero em ~5 minutos)
# ─────────────────────────────────────────
#
# 1. Instalar:
#    pip install fastapi uvicorn sentence-transformers chromadb
#
# 2. Rodar (na primeira vez baixa o modelo ~120MB):
#    uvicorn main:app --reload --port 8000
#
# 3. Testar:
#    curl -X POST http://localhost:8000/resonate \
#         -H "Content-Type: application/json" \
#         -d '{"text": "estou com medo do futuro"}'
#
# 4. Conectar o frontend:
#    No HTML, trocar a função getThought() por:
#
#    async function getThought(input) {
#      try {
#        const res = await fetch('http://localhost:8000/resonate', {
#          method: 'POST',
#          headers: { 'Content-Type': 'application/json' },
#          body: JSON.stringify({ text: input })
#        });
#        const data = await res.json();
#        // data já tem o formato que o frontend espera:
#        // { nodes, count, tone, themes, tags }
#        return data;
#      } catch(e) {
#        // fallback para dados locais se API offline
#        return thoughtDB[input.toLowerCase()] || thoughtDB['war'];
#      }
#    }
#
# ─────────────────────────────────────────
# DEPLOY GRATUITO (Render.com)
# ─────────────────────────────────────────
#
# render.yaml (colocar na raiz do projeto):
#
# services:
#   - type: web
#     name: mapa-ressonancia-api
#     runtime: python
#     buildCommand: pip install fastapi uvicorn sentence-transformers chromadb
#     startCommand: uvicorn main:app --host 0.0.0.0 --port $PORT
#     disk:
#       name: chroma-data
#       mountPath: /app/chroma_db   # persiste o banco entre deploys
#       sizeGB: 1
#
# Limitações do free tier do Render:
#   - Dorme após 15min de inatividade (primeiro request demora ~30s para acordar)
#   - 512MB RAM — suficiente para o modelo MiniLM
#   - 750h/mês gratuitas
