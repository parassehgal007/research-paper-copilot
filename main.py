import argparse

from src.generator import generate_response
from src.ingest import ingest_pdfs  
from src.retriever import query_based_retrieval


def cmd_ingest(args: argparse.Namespace) -> None:
    stats = ingest_pdfs(data_dir=args.data_dir, reindex=args.reindex)
    print(
        f"Seen: {stats['files_seen']} | "
        f"Ingested: {stats['files_ingested']} | "
        f"Skipped: {stats['files_skipped']} | "
        f"Chunks upserted: {stats['chunks_upserted']}"
    )


def cmd_ask(args: argparse.Namespace) -> None:
    hits = query_based_retrieval(query=args.question, top_k=args.top_k)
    if not hits:
        print("No matching passages found in the database.")
        return

    answer = generate_response(hits=hits, query=args.question, model=args.model)
    print(answer)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Research Paper Copilot CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Ingest PDFs into ChromaDB")
    ingest_parser.add_argument("--data-dir", default="./data", help="Folder containing PDFs")
    ingest_parser.add_argument(
        "--reindex",
        action="store_true",
        help="Force re-ingestion of all PDFs even if unchanged",
    )
    ingest_parser.set_defaults(func=cmd_ingest)

    ask_parser = subparsers.add_parser("ask", help="Ask a question over ingested papers")
    ask_parser.add_argument("question", help="Question to answer")
    ask_parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve")
    ask_parser.add_argument("--model", default="llama3.2", help="Ollama model name")
    ask_parser.set_defaults(func=cmd_ask)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()