import sys


def run_server() -> None:
    import uvicorn
    from file_watcher import start_watcher
    start_watcher()
    print("Starting RAG API on http://localhost:8000")
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)


def run_ingest(role: str = "public") -> None:
    from ingest import ingest
    ingest(role_access=role)


def run_cli() -> None:
    """Interactive terminal for quick testing without the web UI."""
    from router import run_agent
    print("\nRAG CLI — type 'exit' to quit")
    while True:
        q = input("\nQuestion: ").strip()
        if q.lower() in ("exit", "quit", "q"):
            break
        if not q:
            continue
        result = run_agent(q, user_role="admin")
        print(f"\nAnswer ({result['route']}):\n{result['answer']}")
        if result["sources"] and result["route"] == "internal":
            print("\nSources:")
            for s in result["sources"]:
                print(f"  {s['file']}, page {s['page']} (score {s['score']})")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "server"

    if cmd == "ingest":
        # Filter out --flags before reading positional args so "--reset" isn't mistaken for a role
        reset = "--reset" in sys.argv
        args = [a for a in sys.argv[2:] if not a.startswith("--")]
        role = args[0] if args else "public"
        from ingest import ingest
        ingest(role_access=role, reset=reset)
    elif cmd == "cli":
        run_cli()
    else:
        run_server()
