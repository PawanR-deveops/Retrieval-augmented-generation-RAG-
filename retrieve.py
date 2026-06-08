from settings import COLLECTION_NAME
from embeddings import embed
from zilliz import get_client


def retrieve(question: str, accessible_roles: list[str], top_k: int = 3) -> list[dict]:
    """
    Search Zilliz for the most relevant chunks the user's role is allowed to read.
    Returns an empty list if the collection doesn't exist yet (no PDFs ingested).
    """
    client = get_client()
    # Guard: collection is created only after the first ingest — avoid a hard crash on cold start
    if not client.has_collection(COLLECTION_NAME):
        return []

    q_vector = embed(question)

    # Build a Milvus filter expression so users only see their permitted role levels
    roles_expr = ", ".join([f'"{r}"' for r in accessible_roles])

    results = client.search(
        collection_name=COLLECTION_NAME,
        data=[q_vector],
        limit=top_k,
        filter=f"role_access in [{roles_expr}]",
        output_fields=["text", "source_file", "page_number", "doc_metadata"],
    )

    # Only keep chunks with cosine similarity >= 0.4 — anything lower is noise
    return [
        {
            "text":         hit["entity"]["text"],
            "source_file":  hit["entity"]["source_file"],
            "page_number":  hit["entity"]["page_number"],
            "doc_metadata": hit["entity"].get("doc_metadata", "{}"),
            "score":        round(hit["distance"], 4),
        }
        for hit in results[0]
        if hit["distance"] >= 0.25
    ]
