import json
import time
import asyncio
from pathlib import Path

from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, Header, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from router import run_agent
from auth import authenticate, create_token, verify_token
from tracer import init_db, log_trace, get_traces
from settings import PDF_PATH

app = FastAPI(title="RAG API", version="1.0.0")
app.mount("/static", StaticFiles(directory="static"), name="static")

# Ensure traces.db table exists before any requests come in
init_db()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class LoginRequest(BaseModel):
    username: str
    password: str


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = "rag-gemini"
    messages: list[ChatMessage]
    stream: bool = False


async def get_current_user(authorization: str | None = Header(default=None)) -> dict:
    """FastAPI dependency — validates the JWT from the Authorization header."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Authorization header")
    user = verify_token(authorization.removeprefix("Bearer ").strip())
    if not user:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    return user


# ── Pages ──────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return FileResponse("static/index.html")


@app.get("/traces")
def traces_page():
    return FileResponse("static/traces.html")


# ── Auth ───────────────────────────────────────────────────────────────────

@app.post("/auth/login")
def login(req: LoginRequest) -> dict:
    user = authenticate(req.username, req.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token = create_token(user["username"], user["role"])
    return {"access_token": token, "token_type": "bearer", "role": user["role"]}


# ── File management ────────────────────────────────────────────────────────

def _ingest_in_bg(path: str, role: str) -> None:
    """Background task: embed a newly uploaded PDF without blocking the HTTP response."""
    from ingest import ingest_file
    ingest_file(path, role_access=role)


@app.post("/upload")
async def upload_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    role: str = "public",
    user: dict = Depends(get_current_user),
):
    if user["role"] not in ("admin", "user"):
        raise HTTPException(status_code=403, detail="Only admin or user can upload files")
    filename = Path(file.filename).name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    dest = Path(PDF_PATH) / filename
    dest.write_bytes(await file.read())
    background_tasks.add_task(_ingest_in_bg, str(dest), role)
    return {"message": f"'{filename}' uploaded. Embedding started in background."}


@app.get("/files")
async def list_files(user: dict = Depends(get_current_user)):
    from ingest import _load_index
    index = _load_index()
    pdf_dir = Path(PDF_PATH)
    return {
        "files": [
            {
                "name":    name,
                "role":    role,
                "size_kb": round((pdf_dir / name).stat().st_size / 1024, 1)
                           if (pdf_dir / name).exists() else 0,
            }
            for name, role in index.items()
        ]
    }


@app.delete("/files/{filename}")
async def remove_file(filename: str, user: dict = Depends(get_current_user)):
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Only admin can delete files")
    from ingest import delete_file
    delete_file(filename)
    p = Path(PDF_PATH) / Path(filename).name
    if p.exists():
        p.unlink()
    return {"message": f"'{filename}' removed"}


# ── OpenAI-compatible chat ─────────────────────────────────────────────────

@app.get("/v1/models")
def list_models() -> dict:
    return {
        "object": "list",
        "data": [{"id": "rag-groq", "object": "model", "owned_by": "local-rag"}],
    }


def _log_query(question: str, result: dict) -> None:
    print(f"\n{'─'*60}")
    print(f"[QUERY] {question}")
    print(f"[ROUTE] {result['route']}")
    if result["route"] == "internal" and result["sources"]:
        print("[SOURCES]")
        for s in result["sources"]:
            print(f"  ├─ File  : {s['file']}")
            print(f"  ├─ Page  : {s['page']}")
            print(f"  ├─ Score : {s['score']:.3f}")
            preview = s.get("chunk_preview", "")
            if preview:
                print(f"  └─ Chunk : \"{preview}...\"")
            print()
    else:
        print("[SOURCE] Web search (DuckDuckGo)")
    print(f"{'─'*60}\n")


def _build_response(req: ChatRequest, result: dict) -> dict:
    """Build the standard OpenAI-compatible JSON response from a completed agent result."""
    sources_text = ""
    if result["route"] == "internal" and result["sources"]:
        lines = [
            f"- **{s['file']}**, page {s['page']} (score: {s['score']:.3f})"
            for s in result["sources"]
        ]
        sources_text = "\n\n**Sources:**\n" + "\n".join(lines)

    return {
        "id":      "chatcmpl-rag",
        "object":  "chat.completion",
        "model":   req.model,
        "route":   result["route"],
        "choices": [
            {
                "index":         0,
                "message":       {"role": "assistant", "content": result["answer"] + sources_text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


@app.post("/v1/chat/completions")
async def chat(req: ChatRequest, user: dict = Depends(get_current_user)):
    last_msg = next((m.content for m in reversed(req.messages) if m.role == "user"), "")
    if not last_msg:
        raise HTTPException(status_code=400, detail="No user message found")

    start = time.time()
    try:
        # run_agent is synchronous (LangGraph) — run it in a thread so we don't block the event loop
        result = await asyncio.get_event_loop().run_in_executor(
            None, lambda: run_agent(last_msg, user_role=user.get("role", "public"))
        )
    except Exception as e:
        print(f"[ERROR] run_agent failed: {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    duration_ms = int((time.time() - start) * 1000)

    _log_query(last_msg, result)
    log_trace(last_msg, result["route"], result["answer"], result["sources"], duration_ms)

    if not req.stream:
        # ── Non-streaming: return full JSON response ───────────────────────
        return _build_response(req, result)

    # ── Streaming: emit SSE tokens (OpenAI chunk format) ──────────────────
    # The LLM already ran above; we stream the finished answer word-by-word.
    # This is compatible with Open Web UI and any OpenAI streaming client.
    sources_text = ""
    if result["route"] == "internal" and result["sources"]:
        lines = [
            f"- **{s['file']}**, page {s['page']} (score: {s['score']:.3f})"
            for s in result["sources"]
        ]
        sources_text = "\n\n**Sources:**\n" + "\n".join(lines)

    full_text = result["answer"] + sources_text

    async def sse_generator():
        # Emit answer word-by-word so the client sees a live typing effect
        words = full_text.split(" ")
        for i, word in enumerate(words):
            token = word if i == 0 else " " + word
            chunk = {
                "id":      "chatcmpl-rag",
                "object":  "chat.completion.chunk",
                "model":   req.model,
                "route":   result["route"],
                "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk)}\n\n"
            await asyncio.sleep(0)   # yield control so FastAPI can flush the chunk

        # Final chunk signals end of stream
        stop_chunk = {
            "id":      "chatcmpl-rag",
            "object":  "chat.completion.chunk",
            "model":   req.model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(stop_chunk)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse_generator(), media_type="text/event-stream")


# ── Traces API ─────────────────────────────────────────────────────────────

@app.get("/api/traces")
def api_traces():
    return get_traces()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
