import os

from settings import LANGFUSE_HOST, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY

# Langfuse reads these env vars automatically
os.environ["LANGFUSE_PUBLIC_KEY"] = LANGFUSE_PUBLIC_KEY
os.environ["LANGFUSE_SECRET_KEY"] = LANGFUSE_SECRET_KEY
os.environ["LANGFUSE_HOST"]       = LANGFUSE_HOST


def get_langfuse_callback():
    """Return a Langfuse callback handler, or None if keys are not configured yet."""
    if not LANGFUSE_PUBLIC_KEY or not LANGFUSE_SECRET_KEY:
        return None
    from langfuse.langchain import CallbackHandler
    return CallbackHandler()
