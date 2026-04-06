import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.document_loader import load_all_documents
from src.chunker import split_documents
from src.embedder import Embedder, get_texts_from_chunks
from src.vector_store import VectorStore
from src.retriever import retrieve, build_context
from src.llm import call_llm, test_connection

BASE_DIR = Path(__file__).parent
DOCS_DIR = BASE_DIR / "data" / "docs"
VECTOR_STORE_DIR = BASE_DIR / "data" / "vector_store"



def index_documents(embedder: Embedder, vector_store: VectorStore, force: bool = False):

    if not force and not vector_store.is_empty():
        count = vector_store.collection.count()
        print(f"\n[INFO] Vector store already contains {count} chunks.")
        print("[INFO] Skipping indexing. Use --reindex to re-embed all documents.")
        return

    if force:
        print("\n[INFO] --reindex flag detected. Clearing existing data...")
        vector_store.clear()

    # STEP 1: Load documents
    print("\n" + "=" * 55)
    print("  STEP 1: Loading documents from data/docs/")
    print("=" * 55)
    documents = load_all_documents(str(DOCS_DIR))

    if not documents:
        print("[ERROR] No documents found in data/docs/. Exiting.")
        sys.exit(1)

    # STEP 2: Split into chunks
    print("\n" + "=" * 55)
    print("  STEP 2: Splitting documents into chunks")
    print("=" * 55)
    chunks = split_documents(documents, chunk_size=600, chunk_overlap=100)

    # STEP 3: Generate embeddings
    print("\n" + "=" * 55)
    print("  STEP 3: Generating embeddings")
    print("  (Converting each chunk to a numeric vector)")
    print("=" * 55)
    texts = get_texts_from_chunks(chunks)
    embeddings = embedder.embed_texts(texts)

    # STEP 4: Store in vector database
    print("\n" + "=" * 55)
    print("  STEP 4: Storing embeddings in ChromaDB")
    print("=" * 55)
    vector_store.add_chunks(chunks, embeddings)

    print("\n[SUCCESS] ✓ All documents indexed and ready for search!\n")

# QUERY PHASE (Steps 5–6)
# Retrieve → Generate
# This runs every time a user asks a question.

def answer_question(
    query: str,
    embedder: Embedder,
    vector_store: VectorStore,
    top_k: int = 3
) -> tuple[str, list[dict]]:
    
    # STEP 5: Retrieve relevant chunks
    print("\n" + "=" * 55)
    print("  STEP 5: Retrieving relevant context chunks")
    print("=" * 55)
    retrieved_chunks = retrieve(query, embedder, vector_store, top_k=top_k)

    if not retrieved_chunks:
        msg = "I could not find any relevant information to answer this question."
        print(f"[WARN] {msg}")
        return msg, []

    context = build_context(retrieved_chunks)

    # STEP 6: Generate answer with LLM
    print("\n" + "=" * 55)
    print("  STEP 6: Generating answer with LLM (OpenRouter)")
    print("=" * 55)
    answer = call_llm("", context, query)

    # Display the final answer
    print("\n" + "=" * 55)
    print("  ANSWER:")
    print("=" * 55)
    print(answer)
    print()

    return answer, retrieved_chunks


def main():
    parser = argparse.ArgumentParser(
        description="RAG System — Ask questions about your documents"
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Clear existing embeddings and re-index all documents from scratch."
    )
    parser.add_argument(
        "--test-llm",
        action="store_true",
        help="Test the OpenRouter API connection and exit."
    )
    args = parser.parse_args()

    print("\n" + "=" * 55)
    print("  RAG SYSTEM — Machine Learning Knowledge Base")
    print("=" * 55)

    if args.test_llm:
        success = test_connection()
        if success:
            print("\n✓ OpenRouter is working. You're ready to run the full pipeline!")
        else:
            print("\n✗ OpenRouter connection failed. Check your .env file.")
        return

    print("\n[INIT] Setting up components...")
    embedder = Embedder()
    vector_store = VectorStore(persist_directory=str(VECTOR_STORE_DIR))

    # Index documents (Steps 1–4)
    index_documents(embedder, vector_store, force=args.reindex)

    # Interactive Q&A loop (Steps 5–6)
    print("=" * 55)
    print("  READY! Ask any question about Machine Learning.")
    print("  Type 'quit' or 'exit' to stop.")
    print("  Type 'sources' after an answer to see retrieved chunks.")
    print("=" * 55)

    last_retrieved = []  # Keep track of last retrieval for 'sources' command

    while True:
        try:
            query = input("\n❓ Your question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye!")
            break

        if not query:
            continue

        if query.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        # Special command: show the retrieved source chunks
        if query.lower() == "sources":
            if not last_retrieved:
                print("[INFO] No recent retrieval to show. Ask a question first.")
            else:
                print("\n--- Retrieved Source Chunks ---")
                for chunk in last_retrieved:
                    print(f"\n[Rank {chunk['rank']}] "
                          f"Source: {chunk['metadata'].get('source_file', 'unknown')} | "
                          f"Score: {chunk['similarity_score']:.3f}")
                    print(chunk["content"][:400])
                    print("...")
            continue

        # Answer the question
        answer, last_retrieved = answer_question(query, embedder, vector_store)

        print("[TIP] Type 'sources' to see which document chunks were used.")


if __name__ == "__main__":
    main()
