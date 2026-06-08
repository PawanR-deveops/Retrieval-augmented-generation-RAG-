from pathlib import Path

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

from settings import PDF_PATH


class _PDFHandler(FileSystemEventHandler):
    def __init__(self, role_access: str = "public"):
        self._role = role_access

    def on_created(self, event):
        if not event.is_directory and str(event.src_path).lower().endswith(".pdf"):
            print(f"\n[AUTO-EMBED] New file detected: {Path(event.src_path).name}")
            # Import here to avoid circular import at module load
            from ingest import ingest_file
            ingest_file(event.src_path, self._role)


def start_watcher(role_access: str = "public") -> Observer:
    """Start watching PDF_PATH for new PDF files and auto-embed them."""
    Path(PDF_PATH).mkdir(parents=True, exist_ok=True)
    observer = Observer()
    observer.schedule(_PDFHandler(role_access), PDF_PATH, recursive=False)
    observer.daemon = True
    observer.start()
    print(f"[AUTO-EMBED] Watching '{PDF_PATH}/' for new PDFs...")
    return observer
