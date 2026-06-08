# RAG System — Retrieval-Augmented Generation API

A production-ready RAG (Retrieval-Augmented Generation) system built with FastAPI, LangGraph, and Zilliz Cloud. It answers questions from ingested PDF documents using semantic vector search, with an intelligent agent that decides whether to search internal documents or fall back to the web.

---

## Features

- **PDF Ingestion** — Recursive chunking, embedding generation, and storage in Zilliz Cloud (128 clean chunks with accurate page-level metadata)
- **Semantic Vector Search** — Embedding-based retrieval with real page numbers and source citations
- **LangGraph Agent Routing** — LLM decides whether to use internal RAG search or DuckDuckGo web search fallback
- **Role-Based Access Control** — JWT authentication with metadata filtering per user role
- **Streaming Responses** — Server-Sent Events (SSE) compatible with Open Web UI
- **Langfuse Tracing** — Full observability with cloud-based logging
- **OpenAI-Compatible API** — Drop-in endpoint compatible with Open Web UI and other clients
- **Chat UI** — Login page, dark theme, and source citation display

---

## Tech Stack

| Layer | Technology |
|---|---|
| API Framework | FastAPI |
| LLM Inference | Groq |
| Agent Orchestration | LangGraph |
| Vector Database | Zilliz Cloud |
| Embeddings | LangChain Embeddings |
| Web Search Fallback | DuckDuckGo |
| Tracing / Observability | Langfuse |
| Authentication | JWT (Role-Based) |
| Streaming | Server-Sent Events (SSE) |
| Frontend | Custom Chat UI (dark theme) |

---

## Project Structure

```
rag-system/
├── ingestion/
│   ├── pdf_loader.py        # PDF loading and recursive chunking
│   ├── embedder.py          # Embedding generation
│   └── zilliz_uploader.py   # Vector storage and metadata tagging
├── retrieval/
│   ├── vector_search.py     # Semantic search with page number extraction
│   └── metadata_filter.py   # Role-based metadata filtering
├── agent/
│   ├── graph.py             # LangGraph agent routing logic
│   ├── rag_tool.py          # Internal RAG search tool
│   └── web_search_tool.py   # DuckDuckGo web search fallback
├── auth/
│   └── jwt_handler.py       # JWT login and role-based access
├── api/
│   ├── main.py              # FastAPI app with OpenAI-compatible endpoint
│   └── streaming.py         # SSE streaming handler
├── tracing/
│   └── langfuse_logger.py   # Langfuse cloud tracing integration
├── ui/
│   └── chat_ui/             # Chat interface with login and source display
├── .env.example             # Environment variable template
└── requirements.txt
```

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/your-username/rag-system.git
cd rag-system
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and fill in your credentials:

```env
# LLM
GROQ_API_KEY=your_groq_api_key

# Vector DB
ZILLIZ_URI=your_zilliz_cloud_uri
ZILLIZ_TOKEN=your_zilliz_token

# Auth
JWT_SECRET=your_jwt_secret

# Tracing
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_SECRET_KEY=your_langfuse_secret_key
LANGFUSE_HOST=https://cloud.langfuse.com
```

### 4. Ingest your PDFs

Place your PDF files in the `data/` folder, then run:

```bash
python ingestion/pdf_loader.py
```

This chunks, embeds, and uploads your documents to Zilliz Cloud with page-level metadata.

### 5. Start the API server

```bash
uvicorn api.main:app --reload
```

The server runs at `http://localhost:8000` with an OpenAI-compatible endpoint at `/v1/chat/completions`.

---

## Usage

### Query via curl

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer <your_jwt_token>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "rag-agent",
    "messages": [{"role": "user", "content": "What does the document say about X?"}],
    "stream": true
  }'
```

### Connect to Open Web UI

Point Open Web UI to `http://localhost:8000` as a custom OpenAI-compatible endpoint. Streaming works out of the box via SSE.

---

## How It Works

```
User Query
    │
    ▼
JWT Auth & Role Check
    │
    ▼
LangGraph Agent
    ├── Internal RAG Search (Zilliz vector search + page citations)
    └── Web Search Fallback (DuckDuckGo)
    │
    ▼
LLM Response (Groq)
    │
    ▼
Streaming SSE Response ──► Langfuse Trace Log
```

1. The user sends a query with a JWT token.
2. The LangGraph agent decides whether to search the ingested PDFs or fall back to the web.
3. If using RAG, it retrieves the most relevant chunks with page numbers and source filenames.
4. The LLM generates a response using retrieved context and streams it back via SSE.
5. Every step is logged to Langfuse for observability.

---

## API Reference

### `POST /v1/chat/completions`

OpenAI-compatible chat endpoint.

**Headers:**
- `Authorization: Bearer <token>`
- `Content-Type: application/json`

**Body:**
```json
{
  "model": "rag-agent",
  "messages": [{ "role": "user", "content": "Your question here" }],
  "stream": true
}
```

**Response:** Streamed SSE chunks in OpenAI format, with source citations included in the final message.

### `POST /auth/login`

Returns a JWT token for authenticated access.

```json
{ "username": "user", "password": "password" }
```

---

## Source Citations

Each RAG response includes source metadata:

```
Answer: The policy states that...

Sources:
  - company_handbook.pdf — Page 12
  - onboarding_guide.pdf — Page 4
```

---

## Observability

All queries, retrievals, LLM calls, and routing decisions are traced in Langfuse. Open your Langfuse dashboard to view latency, token usage, and trace trees for every request.

---

## Development Timeline

| Date | Milestone |
|---|---|
| June 1 | Learned vector DBs, embeddings, chunking, semantic/hybrid search |
| June 2 | Initial RAG build — chunking, embeddings, vector search, LLM pipeline |
| June 3 | JWT auth, metadata filtering, LangGraph routing, DuckDuckGo fallback, FastAPI server, Chat UI |
| June 8 | Langfuse tracing active, RAG search fixed, real page numbers, SSE streaming, PDFs re-ingested |

---

## License

MIT
