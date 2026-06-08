from pymilvus import MilvusClient
from settings import ZILLIZ_URI, ZILLIZ_TOKEN

# Module-level singleton — one TCP connection shared across all requests
_client: MilvusClient | None = None


def get_client() -> MilvusClient:
    """Return the shared Zilliz client, creating it on first call."""
    global _client
    if _client is None:
        if not ZILLIZ_URI or not ZILLIZ_TOKEN:
            raise ValueError("ZILLIZ_URI and ZILLIZ_TOKEN must be set in .env")
        _client = MilvusClient(uri=ZILLIZ_URI, token=ZILLIZ_TOKEN)
    return _client
