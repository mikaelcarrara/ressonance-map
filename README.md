# Mapa de Ressonância

> *Você não está pensando isso sozinho.*

Uma interface contemplativa que mostra como seu pensamento ressoa com o de outras pessoas — sem expor ninguém, sem likes, sem rostos. Só padrões.

---

## O que é isso

Mapa de Ressonância é um experimento de UX empático construído sobre IA semântica. Quando você digita um pensamento, o sistema encontra os temas emocionais coletivos mais próximos e os visualiza como uma constelação em movimento.

Não é uma rede social. Não há perfis, seguidores ou engajamento. É uma camada social da IA que responde a uma pergunta simples: *quantas outras pessoas estão sentindo algo parecido agora?*

---

## Como funciona (versão simples)

```
você digita "estou com medo do futuro"
        ↓
o sistema transforma em vetor semântico
        ↓
compara com milhares de pensamentos anônimos
        ↓
retorna os temas mais próximos:
  • ansiedade (82%)
  • incerteza criativa (74%)
  • coragem (61%)
        ↓
visualiza como constelação interativa
```

Seu texto nunca é armazenado. O que persiste é apenas o vetor matemático — irreversível para o texto original.

---

## Estrutura do projeto

```
mapa-ressonancia/
├── frontend/
│   └── index.html          # Interface completa (single file)
└── backend/
    ├── main.py              # API FastAPI — único endpoint: POST /resonate
    ├── embeddings.py        # Modelo local sentence-transformers
    ├── store.py             # ChromaDB — banco vetorial local
    ├── classifier.py        # Agrupa resultados em nós temáticos
    ├── corpus.py            # Frases-semente que inicializam o banco
    └── schema.py            # Modelos Pydantic (request/response)
```

---

## Setup em 5 minutos

**Pré-requisitos:** Python 3.9+ (Windows, macOS ou Linux)

```bash
# 1. Clonar e entrar no projeto
git clone https://github.com/seu-usuario/mapa-ressonancia
cd mapa-ressonancia/backend

# 2. (Opcional) Criar ambiente virtual
python -m venv .venv
# Windows PowerShell:
.\\.venv\\Scripts\\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

# 3. Instalar dependências
python -m pip install --upgrade pip
pip install fastapi uvicorn sentence-transformers chromadb

# 4. Rodar a API (primeira vez baixa ~120MB do modelo)
python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Na primeira inicialização você verá:
```
Carregando modelo de embeddings...
Corpus: 32 fragmentos no banco.
Pronto.
INFO: Uvicorn running on http://127.0.0.1:8000
```

**Abrir o frontend:** abra `frontend/index.html` diretamente no navegador.

**Dica (Windows):** se o PowerShell bloquear a ativação do venv:
```
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned -Force
```

---

## API

### `POST /resonate`

Recebe um pensamento, retorna nós de ressonância.

**Request:**
```json
{ "text": "estou com medo do futuro" }
```

**Response:**
```json
{
  "nodes": [
    {
      "id": "A",
      "similarity": 82,
      "theme": "ansiedade",
      "emotion": "paralisia",
      "color": "#f59e6b",
      "frag": "Às vezes o futuro parece uma parede."
    }
  ],
  "count": 147,
  "tone": "ansiedade esperançosa",
  "themes": ["ansiedade", "incerteza criativa", "coragem"],
  "tags": ["paralisia", "ambivalência", "coragem"]
}
```

### `GET /health`
```json
{ "status": "ok", "fragments": 847 }
```

> Observação: `/resonate` aceita apenas POST. Uma chamada GET direta pode retornar “Not Found”.

---

## Deploy gratuito (Render.com)

Crie um arquivo `render.yaml` na raiz do projeto:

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
        value: /app/chroma_db/models   # cache do modelo persiste no disco
```

Frontend: deploy estático no Vercel ou Netlify — arraste o `frontend/` e pronto.

**Custo total: $0.**

> Limitação do free tier: a API dorme após 15min de inatividade. O primeiro request depois demora ~30s para acordar. Irrelevante para MVP.

---

## Frontend estático (GitHub Pages)

- Crie um repositório `ressonance` no seu GitHub.
- Coloque o `frontend/index.html` na pasta `docs/` ou na raiz.
- Em Settings → Pages, escolha a branch e a pasta (`/docs`).
- Ajuste a URL da API no HTML com uma constante:

```html
<script>
const API_URL = 'https://mapa-ressonancia-api.onrender.com';
async function getThought(input) {
  try {
    const res = await fetch(`${API_URL}/resonate`, {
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
</script>
```

Para o cold start do Render, o `index.html` já inclui um overlay de “ressonando…” enquanto aguarda a resposta.

> A raiz `https://mapa-ressonancia-api.onrender.com/` via GET pode retornar “Not Found”. O endpoint correto é `POST /resonate`.

---

## Privacidade por design

| O que acontece | Detalhe |
|---|---|
| Texto digitado | Usado só para gerar o vetor. Descartado imediatamente. |
| Vetor armazenado | 384 números. Matematicamente irreversível para o texto. |
| Identificação do usuário | Inexistente. Nenhum cookie, IP ou session ID. |
| Timestamp | Armazenado em bucket de 1 hora — impossível rastrear quem pensou o quê. |
| Fragmentos visíveis | São do corpus seed, não de usuários reais. |

---

## Expandindo o corpus

O arquivo `corpus.py` contém as frases-semente que inicializam o sistema. Para melhorar a precisão em temas específicos, adicione entradas:

```python
{ "text": "Sinto que não pertenço a lugar nenhum.",
  "theme": "pertencimento",  "emotion": "isolamento",  "color": "#a78bfa" },
```

O sistema detecta automaticamente inputs com baixa similaridade (< 0.5) — esses são os pontos onde o corpus precisa crescer.

---

## Visualizações

| Modo | O que mostra |
|---|---|
| Constellation Map | Nós orbitando o pensamento central. Tamanho = % ressonância. |
| Resonance Wave Field | Ondas de interferência entre temas. |
| Topographic Consciousness | Mapa topográfico do campo emocional coletivo. |

---

## Tecnologias

**Frontend:** HTML/CSS/JS vanilla, Canvas API, Google Fonts (Cormorant Garamond, DM Mono, Outfit)

**Backend:** FastAPI, sentence-transformers (`paraphrase-multilingual-MiniLM-L12-v2`), ChromaDB

**Sem dependências externas pagas.** Sem OpenAI, sem banco de dados gerenciado, sem serviços de terceiros.

---

## Licença

MIT
