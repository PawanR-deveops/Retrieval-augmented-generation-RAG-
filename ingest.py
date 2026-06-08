import json
from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pymilvus import DataType, MilvusClient

from settings import COLLECTION_NAME, EMBED_DIM, PDF_PATH
from embeddings import embed
from zilliz import get_client

# Local JSON file that tracks which PDFs have been embedded and at what role level.
# This prevents re-embedding the same file on every server restart.
_INDEX_FILE = Path(PDF_PATH) / ".embedded_index.json"


def _load_index() -> dict:
    if _INDEX_FILE.exists():
        try:
            return json.loads(_INDEX_FILE.read_text())
        except Exception:
            return {}
    return {}


def _save_index(index: dict) -> None:
    _INDEX_FILE.write_text(json.dumps(index, indent=2))


def _build_schema():
    """Define the Zilliz collection schema. EMBED_DIM must match the embedding model output."""
    schema = MilvusClient.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field("id",           DataType.INT64,        is_primary=True)
    schema.add_field("vector",       DataType.FLOAT_VECTOR, dim=EMBED_DIM)
    schema.add_field("text",         DataType.VARCHAR,      max_length=65535)
    schema.add_field("source_file",  DataType.VARCHAR,      max_length=512)
    schema.add_field("page_number",  DataType.INT64)
    schema.add_field("role_access",  DataType.VARCHAR,      max_length=64)
    schema.add_field("doc_metadata", DataType.VARCHAR,      max_length=4096)
    return schema


def _ensure_collection() -> None:
    """Create the collection with a COSINE index the first time it's needed."""
    client = get_client()
    if not client.has_collection(COLLECTION_NAME):
        index_params = client.prepare_index_params()
        index_params.add_index("vector", metric_type="COSINE", index_type="AUTOINDEX")
        client.create_collection(
            collection_name=COLLECTION_NAME,
            schema=_build_schema(),
            index_params=index_params,
        )


def _embed_and_store(pdf_path: Path, role_access: str, extra_metadata: dict | None = None) -> int:
    """
    Extract text from a PDF page-by-page (real page numbers), split into
    500-char chunks, embed each chunk, and bulk-insert into Zilliz.
    Returns the number of chunks stored (0 means the PDF had no extractable text).
    """
    # Extract per-page text so each chunk carries the correct page number
    reader = PdfReader(str(pdf_path))
    docs = []
    for page_num, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if page_text:
            docs.append(Document(
                page_content=page_text,
                metadata={"source": pdf_path.name, "page": page_num},
            ))

    if not docs:
        return 0

    # split_documents preserves metadata → each chunk keeps its page number
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50
    ).split_documents(docs)

    metadata_json = json.dumps(extra_metadata or {})
    data = [
        {
            "vector":       embed(chunk.page_content),
            "text":         chunk.page_content,
            "source_file":  chunk.metadata.get("source", pdf_path.name),
            "page_number":  int(chunk.metadata.get("page", 0)),
            "role_access":  role_access,
            "doc_metadata": metadata_json,
        }
        for chunk in chunks
    ]
    get_client().insert(collection_name=COLLECTION_NAME, data=data)
    return len(data)


def ingest_file(pdf_path: str | Path, role_access: str = "public", extra_metadata: dict | None = None) -> None:
    """Embed a single PDF. Skips if already embedded. Safe to call from file watcher."""
    pdf_path = Path(pdf_path)
    index = _load_index()

    if pdf_path.name in index:
        print(f"  [SKIP] {pdf_path.name} already embedded")
        return

    _ensure_collection()
    print(f"  [EMBED] {pdf_path.name} ...")
    count = _embed_and_store(pdf_path, role_access, extra_metadata)
    if count:
        index[pdf_path.name] = role_access
        _save_index(index)
        print(f"  [OK]   {count} chunks stored from '{pdf_path.name}' (role='{role_access}')")
    else:
        print(f"  [WARN] No text extracted from '{pdf_path.name}'")


def delete_file(filename: str) -> None:
    """Remove all chunks of a file from Zilliz and the embedded index."""
    client = get_client()
    if client.has_collection(COLLECTION_NAME):
        client.delete(
            collection_name=COLLECTION_NAME,
            filter=f'source_file == "{filename}"',
        )
        print(f"  [DELETE] Removed chunks for '{filename}' from Zilliz")
    index = _load_index()
    if filename in index:
        del index[filename]
        _save_index(index)
        print(f"  [DELETE] Removed '{filename}' from index")


def ingest(role_access: str = "public", extra_metadata: dict | None = None, reset: bool = False) -> None:
    """Batch ingest all PDFs in PDF_PATH. Incremental by default — skips already-embedded files.
    Pass reset=True to drop the collection and re-embed everything from scratch."""
    pdf_dir = Path(PDF_PATH)
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        print("No PDFs found. Place .pdf files in the 'files/' folder.")
        return

    if reset:
        client = get_client()
        if client.has_collection(COLLECTION_NAME):
            client.drop_collection(COLLECTION_NAME)
            print("[RESET] Dropped existing collection.")
        _save_index({})

    index = _load_index()
    new_pdfs = [p for p in pdfs if p.name not in index]

    if not new_pdfs:
        print(f"All {len(pdfs)} PDF(s) already embedded. Nothing new to process.")
        return

    print(f"\nIngesting PDFs from '{PDF_PATH}'...")
    print(f"  Total: {len(pdfs)}  |  New: {len(new_pdfs)}  |  Skipped: {len(pdfs) - len(new_pdfs)}")

    _ensure_collection()

    for pdf_path in new_pdfs:
        print(f"\n  Processing: {pdf_path.name}")
        count = _embed_and_store(pdf_path, role_access, extra_metadata)
        if count:
            index[pdf_path.name] = role_access
            _save_index(index)
            print(f"  [OK] {count} chunks stored (role='{role_access}')")
        else:
            print(f"  [WARN] No text extracted — skipping")

    print(f"\nDone. {len(new_pdfs)} new PDF(s) embedded.\n")
