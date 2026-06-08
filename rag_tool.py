from langchain_core.tools import Tool

from auth import get_accessible_roles
from retrieve import retrieve


def rag_search(question: str, user_role: str = "public") -> dict:
    """
    Retrieve relevant chunks from Zilliz and return context text + source metadata.
    The user_role controls which documents are visible (role-based access).
    Returns empty context string when no chunks pass the similarity threshold.
    """
    chunks = retrieve(question, get_accessible_roles(user_role), top_k=3)
    if not chunks:
        # Empty sources list signals router to fall back to web search
        return {"context": "No relevant documents found.", "sources": []}
    return {
        "context": "\n\n".join(c["text"] for c in chunks),
        "sources": [
            {
                "file":          c["source_file"],
                "page":          c["page_number"],
                "score":         c["score"],
                # Short preview shown in the UI tooltip / server logs
                "chunk_preview": c["text"][:150].replace("\n", " "),
            }
            for c in chunks
        ],
    }


def create_rag_tool(user_role: str = "public") -> Tool:
    """Wrap rag_search as a LangChain Tool (used when building tool-calling agents)."""
    def _search(question: str) -> str:
        return rag_search(question, user_role)["context"]

    return Tool(
        name="internal_document_search",
        func=_search,
        description="Search internal company documents for policies, procedures, or proprietary knowledge.",
    )
