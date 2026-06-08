import os
from dotenv import load_dotenv

load_dotenv()

# ── Vector DB (Zilliz Cloud / Milvus) ─────────────────────────────────────────
ZILLIZ_URI   = os.getenv("ZILLIZ_URI", "")
ZILLIZ_TOKEN = os.getenv("ZILLIZ_TOKEN", "")

# ── LLM providers ─────────────────────────────────────────────────────────────
# OPENROUTER_API_KEY — primary LLM (free, never expires)
#   Get key at: https://openrouter.ai/keys  → "Create Key"
#   Key starts with "sk-or-v1-..."
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
COHERE_API_KEY     = os.getenv("COHERE_API_KEY", "")  # primary LLM — https://dashboard.cohere.com/api-keys
GEMINI_KEY         = os.getenv("GEMINI_KEY", "")      # backup (needs AIza... format)
GROQ_API_KEY       = os.getenv("GROQ_API_KEY", "")    # no longer used (account restricted)

# ── Langfuse LLM tracing (optional — leave blank to disable) ──────────────────
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST       = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

# ── API auth ──────────────────────────────────────────────────────────────────
JWT_SECRET = os.getenv("JWT_SECRET", "change-me")  # override in .env before production

# ── Storage ───────────────────────────────────────────────────────────────────
COLLECTION_NAME  = os.getenv("COLLECTION_NAME", "rag_docs")
PDF_PATH         = os.getenv("PDF_PATH", "files")

# all-MiniLM-L6-v2 produces 384-dim vectors; EMBED_DIM must match the Zilliz schema
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_DIM        = 384
