# Mapa de Ressonância — Technical Deep Dive

---

## 1. Visão geral da arquitetura

O sistema tem três responsabilidades distintas que não se misturam:

```
┌─────────────────────────────────────────────────────────┐
│  FRONTEND                                                │
│  Canvas API + animações                                  │
│  Renderiza constelação, waves, topografia                │
│  Fallback local se API offline                           │
└────────────────────┬────────────────────────────────────┘
                     │ POST /resonate { text }
                     ▼
┌─────────────────────────────────────────────────────────┐
│  BACKEND (FastAPI)                                       │
│                                                          │
│  text → embed() → vector                                 │
│                      ↓                                   │
│               find_similar()                             │
│                      ↓                                   │
│               build_nodes()          texto descartado ✗  │
│                      ↓                                   │
│               store_anonymous()      vetor salvo ✓       │
│                      ↓                                   │
│               { nodes, count, tone } → response          │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────┐
│  CHROMADB (arquivo local)                                │
│  { id, vector[384], theme, emotion, color, frag,         │
│    ts_bucket }                                           │
│  Nunca armazena texto original.                          │
└─────────────────────────────────────────────────────────┘
```

---

## 1.1. Execução local e ergonomia

- Em Windows, priorize `python -m uvicorn main:app ...` para evitar problemas de PATH.
- Use venv local (`python -m venv .venv`) para isolar dependências.
- Primeira execução baixa ~120MB do modelo; recomenda-se manter o cache entre reinícios.

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install fastapi uvicorn sentence-transformers chromadb
python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

---

## 2. Embeddings semânticos

### Por que sentence-transformers

O modelo `paraphrase-multilingual-MiniLM-L12-v2` foi escolhido por três razões:

- **Multilingual:** treinado em 50+ idiomas incluindo português. Frases em PT-BR e EN no mesmo espaço semântico.
- **Leve:** 120MB, roda em CPU com ~20ms por chamada. Suficiente para Render.com free tier (512MB RAM).
- **Qualidade:** para similaridade semântica geral — que é o caso de uso aqui — performa próximo de modelos maiores.

### O que é um vetor de embedding

Cada texto é transformado em um ponto num espaço de 384 dimensões. Textos semanticamente similares ficam próximos nesse espaço.

```python
"estou com medo do futuro"         → [0.12, -0.34, 0.89, ...]  # 384 números
"o amanhã me assusta"              → [0.11, -0.31, 0.91, ...]  # próximo
"gosto de sorvete de chocolate"    → [-0.82, 0.44, -0.12, ...] # distante
```

A distância entre vetores é calculada por **cosine similarity** — mede o ângulo entre dois vetores, ignorando magnitude. Resultado entre 0 (oposto) e 1 (idêntico).

### Irreversibilidade

Um vetor não pode ser revertido para o texto original. O processo é:

```
texto → tokenização → 12 camadas de atenção → pooling → normalização → vetor
```

Cada etapa perde informação. Não existe função inversa. Armazenar o vetor é fundamentalmente diferente de armazenar o texto — é a base da privacidade por design do sistema.

---

## 3. Banco vetorial — ChromaDB

### Por que Chroma e não pgvector

pgvector requer Postgres, que requer Docker ou serviço gerenciado. Para MVP zero-custo, Chroma é a escolha certa:

| | ChromaDB | pgvector |
|---|---|---|
| Setup | `pip install chromadb` | Docker + extensão |
| Hosting free | ✅ arquivo local | ❌ precisa de Postgres |
| Performance (< 100k vetores) | equivalente | equivalente |
| SQL queries | ❌ | ✅ |
| Migração futura | simples | simples |

### Estrutura dos documentos

```python
{
    "id":         "user_a3f8b2c1_1234567",  # uuid + ts_bucket
    "embedding":  [0.12, -0.34, ...],        # 384 floats
    "metadata": {
        "theme":     "ansiedade",
        "emotion":   "paralisia",
        "color":     "#f59e6b",
        "frag":      "Às vezes o futuro parece uma parede.",
        "ts_bucket": 1234567                 # hora Unix truncada
    }
}
```

Nota: `frag` armazenado é sempre do corpus seed, nunca o texto digitado pelo usuário.

### Busca por similaridade

```python
results = collection.query(
    query_embeddings=[vector],
    n_results=12,
    include=["metadatas", "distances"]
)
```

Chroma usa **HNSW** (Hierarchical Navigable Small World) — um grafo aproximado que permite busca sub-linear. Para < 100k vetores, a busca é instantânea mesmo em CPU.

### Timestamp bucketing

```python
ts_bucket = int(time.time() // 3600)  # trunca para a hora atual
```

Todos os vetores inseridos na mesma hora recebem o mesmo `ts_bucket`. Isso torna impossível correlacionar qual usuário inseriu qual vetor, mesmo que alguém tenha acesso direto ao banco.

---

## 4. Classificação — do vetor ao nó

### O problema

A busca retorna até 12 fragmentos similares crus. O frontend precisa de 3–5 nós com tema, emoção, cor e um fragmento representativo. `build_nodes()` faz essa redução.

### Algoritmo

```python
def build_nodes(similar: list[dict]) -> list[dict]:

    # 1. Agrupa fragmentos pelo campo 'theme'
    groups = defaultdict(list)
    for item in similar:
        groups[item["theme"]].append(item)

    # 2. Ordena grupos por similaridade média decrescente
    ranked = sorted(
        groups.items(),
        key=lambda x: mean(i["similarity"] for i in x[1]),
        reverse=True
    )

    # 3. Para cada grupo (até 5), cria um nó
    for i, (theme, items) in enumerate(ranked[:5]):
        avg_sim = mean(x["similarity"] for x in items)
        best    = max(items, key=lambda x: x["similarity"])

        node = {
            "id":         chr(65 + i),          # A, B, C, D, E
            "similarity": int(avg_sim * 100),   # 0–100
            "theme":      theme,
            "emotion":    best["emotion"],
            "color":      NODE_COLORS[i],       # paleta fixa por posição
            "frag":       best["frag"],         # fragmento mais representativo
        }
```

### Tom emocional coletivo

O tom é derivado da interseção entre as emoções dos nós e um mapa pré-definido:

```python
TONE_MAP = [
    ({"luto", "medo", "raiva"},            "angústia coletiva"),
    ({"ternura", "saudade", "presença"},   "vulnerabilidade serena"),
    ({"busca", "ambivalência", "dúvida"},  "ansiedade esperançosa"),
    ...
]

def collective_tone(nodes):
    emotions = {n["emotion"] for n in nodes}
    for emotion_set, tone in TONE_MAP:
        if emotions & emotion_set:   # interseção não vazia
            return tone
    return "contemplação silenciosa"
```

---

## 5. Frontend — Canvas e animações

### Arquitetura do canvas

O frontend usa Canvas 2D API com um loop de animação contínuo via `requestAnimationFrame`. Três modos de visualização compartilham o mesmo loop:

```javascript
function render(now) {
    const dt = Math.min(50, now - (time || now - 16));
    time = now;
    drawBg();
    drawParticles(dt);
    if (mode === 'constellation') drawConstellation(dt);
    if (mode === 'waves')         drawWaves();
    if (mode === 'topography')    drawTopography();
    requestAnimationFrame(render);
}
```

`dt` (delta time) garante que as animações rodem na mesma velocidade independente do framerate do dispositivo.

### Sistema de nós — física orbital

Cada nó tem ângulo, raio e velocidade orbital. O movimento é calculado a cada frame:

```javascript
n.angle += n.speed * dt;

// Órbita elíptica (não circular) — mais orgânica
const x = cx + Math.cos(n.angle) * n.radius * breathe;
const y = cy + Math.sin(n.angle * 1.08) * (n.radius * 0.72 * breathe);

// Respiração: raio varia ±4% em ciclo lento
const breathe = 1 + Math.sin(time * 0.0012 + n.heartbeat) * 0.04;
```

O fator `1.08` no eixo Y cria a elipse. `breathe` faz o raio pulsar suavemente — a sensação de que o tema "respira".

### Excitação dos nós

Quando o feed de fragmentos está exibindo o texto de um nó, esse nó entra em estado "excited":

```javascript
// exciteLevel sobe suavemente enquanto ativo, desce quando não
n.exciteLevel += excited
    ? Math.min(0.04, (1 - n.exciteLevel) * 0.06)   // sobe
    : -Math.min(0.03, n.exciteLevel * 0.05);         // desce

const e = n.exciteLevel;  // 0.0 → 1.0

// Efeitos que escalam com e:
// - raio do nó cresce até 70%
// - glow expande e intensifica
// - pulso acelera (beatFreq + e * 0.006)
// - anéis extras aparecem (quando e > 0.3)
```

O resultado é uma transição suave — o nó não "pisca", ele acorda gradualmente.

### Trail (rastro)

```javascript
n.trail.push({ x, y });
if (n.trail.length > 28) n.trail.shift();  // mantém últimos 28 pontos

// Renderiza com alpha e espessura crescentes
for (let i = 1; i < n.trail.length; i++) {
    const a = (i / n.trail.length) * 0.18;
    ctx.lineWidth = (i / n.trail.length) * 2.5;
    ctx.strokeStyle = n.color + toHex(a);
    // ...
}
```

28 pontos a ~60fps = ~0.5 segundos de rastro. Transmite movimento sem poluir visualmente.

### Resize correto do canvas

O bug mais comum em canvas é usar `canvas.offsetWidth` para dimensionar, que retorna 0 antes do layout estar pronto. A solução:

```javascript
function resize() {
    const dpr = window.devicePixelRatio || 1;
    W = stage.clientWidth;   // lê do elemento pai, não do canvas
    H = stage.clientHeight;
    canvas.width  = W * dpr;
    canvas.height = H * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);  // escala para DPR
}

window.addEventListener('load', () => {
    resize();   // só depois do layout completo
    // ...
});
```

O `devicePixelRatio` garante que em displays retina (DPR=2) o canvas renderize em resolução nativa — sem blur.

---

## 6. Corpus seed — design editorial

### Por que frases e não palavras-chave

O modelo semântico captura contexto, não palavras isoladas. "medo" como palavra tem vetor diferente de "às vezes o medo me imobiliza mais que o perigo real" — o segundo carrega nuance emocional que o modelo reconhece em inputs similares.

### Cobertura temática intencional

O corpus seed cobre 8 domínios emocionais:

| Domínio | Fragmentos | Racional |
|---|---|---|
| Conflito / guerra | 5 | Alta frequência em contexto global |
| Amor / conexão | 5 | Universal, alta ressonância |
| Futuro / incerteza | 5 | Relevante para público jovem-adulto |
| Morte / finitude | 4 | Necessário para inputs existenciais |
| Medo / ansiedade | 4 | Um dos temas mais digitados |
| Esperança | 3 | Contraponto emocional necessário |
| Solidão | 3 | Alta prevalência, baixa expressão social |
| Trabalho / propósito | 3 | Contexto contemporâneo |

### Expandindo o corpus em produção

Monitore a similaridade máxima retornada por input. Inputs com `max_similarity < 0.50` indicam temas não cobertos:

```python
# Em main.py, adicione logging:
max_sim = max(x["similarity"] for x in similar)
if max_sim < 0.50:
    logger.warning(f"Low similarity input — corpus gap detected. max_sim={max_sim:.2f}")
```

Esses logs viram uma lista de prioridades para expandir o corpus.

---

## 7. Crescimento orgânico do corpus

O banco começa com 32 fragmentos do corpus seed. A cada input de usuário, um vetor anônimo é adicionado com o tema/emoção inferidos. Depois de alguns dias de uso:

```
Dia 1:    32 vetores  (100% corpus seed)
Dia 7:    ~500 vetores (~94% usuários reais)
Mês 1:    ~5000 vetores (~99% usuários reais)
```

A partir do momento em que vetores reais são maioria, a busca por similaridade começa a retornar fragmentos de usuários reais como representantes dos grupos — mas como o `frag` armazenado é sempre do corpus seed (nunca o texto original), o que aparece na UI continua sendo editorial, não user-generated.

Esse design garante que a interface nunca exibe conteúdo gerado por usuários reais — só padrões agregados.

---

## 8. Escalabilidade

Para o MVP (< 10k usuários/mês), a stack atual é suficiente.

Quando crescer:

| Componente | MVP | Escala |
|---|---|---|
| Embeddings | sentence-transformers local | Manter local ou migrar para worker assíncrono |
| Banco vetorial | ChromaDB arquivo local | Migrar para pgvector (Supabase free) ou Pinecone |
| API | Render.com free | Render paid / Railway / Fly.io |
| Frontend | arquivo estático | CDN (Vercel/Cloudflare Pages) |

A migração de Chroma para pgvector é direta — a interface de `store.py` é a mesma, só muda a implementação.

---

## 9. Segurança e moderação

O sistema tem proteções básicas:

```python
# Limite de tamanho do input
if len(text) > 500:
    raise HTTPException(400, "Pensamento muito longo.")

# Embedding trunca em 512 tokens
vector = model.encode(text[:512], ...)
```

Em produção, adicionar:

- Rate limiting por IP (ex: 10 requests/hora com `slowapi`)
- Filtro de conteúdo antes do embedding (ex: OpenAI Moderation API — gratuita)
- Monitoramento de anomalias no vetor (inputs muito distantes do corpus podem indicar tentativas de injeção)

---

## 10. API e integração

- Endpoints:
  - `POST /resonate` — único endpoint público; GET retorna “Not Found”.
  - `GET /health` — status da aplicação e contagem de fragmentos.
- CORS: em desenvolvimento `allow_origins=["*"]`. Em produção, restrinja para o domínio do frontend em `main.py`.
- Integração no frontend (única mudança funcional):

```javascript
async function getThought(input) {
  try {
    const res = await fetch('https://sua-api.onrender.com/resonate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: input })
    });
    return await res.json();
  } catch(e) {
    const key = input.trim().toLowerCase();
    return thoughtDB[key] || thoughtDB['war'];
  }
}
```

> Observação operacional: evite chamar `GET https://sua-api.onrender.com/resonate` diretamente — retorna 404 por ser POST-only.

---

## 11. Deploy e cold start

- Render.com (free):
  - Monte disco persistente em `/app/chroma_db` para o ChromaDB.
  - Persista o cache do modelo com `SENTENCE_TRANSFORMERS_HOME=/app/chroma_db/models` para evitar novo download a cada cold start.
  - Limitação: dorme após ~15min sem uso; primeiro request leva ~30s.
- Manifesto sugerido:

```yaml
services:
  - type: web
    name: mapa-ressonancia-api
    runtime: python
    buildCommand: pip install fastapi uvicorn sentence-transformers chromadb
    startCommand: uvicorn main:app --host 0.0.0.0 --port $PORT
    disk:
      name: chroma-data
      mountPath: /app/chroma_db
      sizeGB: 1
    envVars:
      - key: SENTENCE_TRANSFORMERS_HOME
        value: /app/chroma_db/models
```

---

## 12. Estrutura de arquivos completa

```
mapa-ressonancia/
│
├── README.md
├── TECHNICAL.md               ← este arquivo
├── render.yaml                ← deploy config
├── requirements.txt
│
├── frontend/
│   └── index.html             ← single file, ~1200 linhas
│                                 CSS + HTML + JS + Canvas
│
└── backend/
    ├── main.py                ← FastAPI app, lifespan, CORS
    ├── schema.py              ← ResonateRequest / ResonateResponse
    ├── embeddings.py          ← SentenceTransformer wrapper
    ├── store.py               ← ChromaDB: seed, query, store, count
    ├── classifier.py          ← build_nodes(), collective_tone()
    └── corpus.py              ← 32 fragmentos seed
```

---

## 13. `requirements.txt`

```
fastapi==0.111.0
uvicorn==0.30.1
sentence-transformers==3.0.1
chromadb==0.5.3
pydantic==2.7.4
```

Versões fixas garantem reprodutibilidade. Atualize com cautela — `sentence-transformers` e `chromadb` têm breaking changes frequentes entre versões menores.
