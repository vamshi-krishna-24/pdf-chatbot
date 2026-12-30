"""CLI entrypoint.

Usage:
  python -m pdfbot.cli build sample_docs/        # ingest + index -> index.pkl
  python -m pdfbot.cli ask "your question"       # query the index
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

INDEX_PATH = Path("index.pkl")
DOCS_DIR = Path("sample_docs")


def cmd_build(args: argparse.Namespace) -> None:
    from .ingest import ingest_directory
    from .index import VectorIndex

    docs = ingest_directory(args.docs_dir)
    if not docs:
        print(f"No PDFs found in {args.docs_dir}")
        sys.exit(1)
    print(f"Ingested {len(docs)} documents.")

    idx = VectorIndex().build(docs)
    idx.save(INDEX_PATH)
    print(f"Indexed {len(idx.chunks)} chunks -> {INDEX_PATH}")


def cmd_ask(args: argparse.Namespace) -> None:
    from .answer import answer
    from .index import VectorIndex
    from .router import classify

    if not INDEX_PATH.exists():
        print("No index found. Run `build` first.")
        sys.exit(1)

    idx = VectorIndex.load(INDEX_PATH)

    route_info = classify(args.question)
    if route_info.route.value == "direct":
        results = []
        strategy = "none"
    else:
        # router maps route -> retrieval strategy
        strategy = "keyword" if route_info.route.value == "keyword" else "hybrid"
        if args.strategy != "auto":
            strategy = args.strategy
        results = idx.search(args.question, top_k=args.top_k * 3, strategy=strategy)[: args.top_k]

    ans = answer(
        args.question, results, mode=args.mode, top_k=args.top_k, route=route_info.route.value
    )

    print(f"\n=== Answer ({ans.mode}, route={route_info.route.value}: {route_info.reason}) ===\n{ans.text}\n")
    print("Sources:")
    for path, page, score in ans.sources:
        print(f"  - {Path(path).name}, page {page} (score {score:.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(prog="pdfbot")
    sub = parser.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="Ingest PDFs and build the vector index")
    b.add_argument("docs_dir", nargs="?", default=str(DOCS_DIR))
    b.set_defaults(func=cmd_build)

    a = sub.add_parser("ask", help="Ask a question against the indexed PDFs")
    a.add_argument("question")
    a.add_argument("--top-k", type=int, default=3)
    a.add_argument("--mode", choices=["auto", "extractive", "llm"], default="auto")
    a.add_argument(
        "--strategy",
        choices=["auto", "hybrid", "semantic", "keyword"],
        default="auto",
        help="override the router's retrieval strategy",
    )
    a.set_defaults(func=cmd_ask)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
