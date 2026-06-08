from typing import Literal, TypedDict

from langchain_cohere import ChatCohere
from langgraph.graph import END, StateGraph

from settings import COHERE_API_KEY
from web_search import web_search
from rag_tool import rag_search
from langfuse_setup import get_langfuse_callback

# ── LLM provider ──────────────────────────────────────────────────────────────
# Uses Cohere (free trial tier) — key never expires.
# Get your key at: https://dashboard.cohere.com/api-keys
# Paste it as COHERE_API_KEY in .env


class AgentState(TypedDict):
    question:  str
    user_role: str
    route:     str      # "internal" or "web" — set by router_node
    context:   str      # retrieved text passed to answer_node
    sources:   list[dict]
    answer:    str


def _llm() -> ChatCohere:
    if not COHERE_API_KEY:
        raise ValueError("COHERE_API_KEY must be set in .env — get one at https://dashboard.cohere.com/api-keys")
    return ChatCohere(model="command-r-08-2024", cohere_api_key=COHERE_API_KEY)


def router_node(state: AgentState) -> AgentState:
    """LLM decides whether the question needs internal docs or web search."""
    prompt = (
        "You are a query router. Reply with EXACTLY one word — 'internal' or 'web'.\n"
        "'internal' = question is about company policies, uploaded documents, internal reports, or proprietary knowledge\n"
        "'web'      = question needs general knowledge, current events, or public information\n\n"
        f"Question: {state['question']}\n\nAnswer:"
    )
    try:
        raw = _llm().invoke(prompt).content.strip().lower()
        route = "internal" if "internal" in raw else "web"
    except Exception as e:
        # LLM unreachable (e.g. bad API key) — default to web so the user still gets an answer
        print(f"[ROUTER] LLM routing failed ({e}), defaulting to web")
        route = "web"
    print(f"[ROUTER] Route decided: {route}")
    return {**state, "route": route}


def rag_node(state: AgentState) -> AgentState:
    """Fetch relevant chunks from Zilliz. On any failure, return empty context so
    _rag_fallback can redirect to web instead of crashing the whole request."""
    try:
        result = rag_search(state["question"], state["user_role"])
        return {**state, "context": result["context"], "sources": result["sources"]}
    except Exception as e:
        print(f"[RAG] Search failed ({e}), will fall back to web")
        return {**state, "context": "", "sources": []}


def web_node(state: AgentState) -> AgentState:
    """Run a DuckDuckGo search and store the results as context for answer_node."""
    return {
        **state,
        "context": web_search(state["question"]),
        "sources": [{"type": "web_search", "query": state["question"]}],
        "route":   "web",  # update route so answer_node uses the right label
    }


def answer_node(state: AgentState) -> AgentState:
    """Generate the final answer using only the retrieved context (internal or web)."""
    source_label = "internal company documents" if state["route"] == "internal" else "web search results"
    prompt = (
        f"Use ONLY the following context from {source_label} to answer the question.\n"
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{state['context']}\n\n"
        f"Question: {state['question']}\n\nAnswer:"
    )
    try:
        answer = _llm().invoke(prompt).content
    except Exception as e:
        print(f"[ANSWER] LLM failed: {type(e).__name__}: {e}")
        # Return a graceful error string — the HTTP layer still returns 200
        answer = f"⚠️ LLM error: {e}"
    return {**state, "answer": answer}


def _route_decision(state: AgentState) -> Literal["rag", "web"]:
    """Edge function: router → rag (internal) or web."""
    return "rag" if state["route"] == "internal" else "web"


def _rag_fallback(state: AgentState) -> Literal["answer", "web"]:
    # sources is empty when RAG found nothing or threw an exception — fall back to web
    return "answer" if state["sources"] else "web"


def _build_graph():
    """
    Graph flow:
        router → (rag | web) → answer → END
    If RAG returns no sources, rag falls back to web before answering.
    """
    g = StateGraph(AgentState)
    g.add_node("router", router_node)
    g.add_node("rag",    rag_node)
    g.add_node("web",    web_node)
    g.add_node("answer", answer_node)
    g.set_entry_point("router")
    g.add_conditional_edges("router", _route_decision,  {"rag": "rag", "web": "web"})
    g.add_conditional_edges("rag",    _rag_fallback,    {"answer": "answer", "web": "web"})
    g.add_edge("web",    "answer")
    g.add_edge("answer", END)
    return g.compile()


# Compiled once at import time — LangGraph compilation is expensive
_graph = _build_graph()


def run_agent(question: str, user_role: str = "public") -> dict:
    """Entry point for server.py. Runs the full RAG pipeline and returns answer + metadata."""
    cb = get_langfuse_callback()
    result = _graph.invoke(
        {
            "question":  question,
            "user_role": user_role,
            "route":     "",
            "context":   "",
            "sources":   [],
            "answer":    "",
        },
        # Pass Langfuse callback only when keys are configured — otherwise skip tracing
        config={"callbacks": [cb]} if cb else {},
    )
    return {
        "answer":  result["answer"],
        "sources": result["sources"],
        "route":   result["route"],
    }
