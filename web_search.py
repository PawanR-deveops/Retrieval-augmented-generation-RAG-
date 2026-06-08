# ddgs is the newer package name; duckduckgo_search is the older one — support both
try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS
from langchain_core.tools import Tool


def web_search(query: str, max_results: int = 5) -> str:
    """Search DuckDuckGo and return results as plain text for the LLM context."""
    try:
        results = DDGS().text(query, max_results=max_results)
        if not results:
            return "No results found."
        return "\n\n".join(
            f"Title: {r['title']}\nURL: {r['href']}\nSnippet: {r['body']}"
            for r in results
        )
    except Exception as e:
        return f"Search error: {e}"


# Tool object used when wiring web_search into a LangChain agent/graph
web_search_tool = Tool(
    name="web_search",
    func=web_search,
    description="Search the web for general knowledge, current events, or info not in internal documents.",
)
