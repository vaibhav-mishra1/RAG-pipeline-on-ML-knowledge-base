from src.embedder import Embedder
from src.vector_store import VectorStore


def retrieve(
    query: str,
    embedder: Embedder,
    vector_store: VectorStore,
    top_k: int = 3
) -> list[dict]:

    print(f"\n[RETRIEVAL] Query: '{query}'")

    query_vector = embedder.embed_query(query)
    results = vector_store.search(query_vector, top_k=top_k)

    print(f"[RETRIEVAL] Found {len(results)} relevant chunks:")
    for r in results:
        source = r["metadata"].get("source_file", "unknown")
        score = r["similarity_score"]
        preview = r["content"][:80].replace("\n", " ")
        print(f"  [{r['rank']}] Score={score:.3f} | {source} | '{preview}...'")

    return results


def build_context(retrieved_chunks: list[dict]) -> str:

    if not retrieved_chunks:
        return "No relevant context found."

    context_parts = []
    for chunk in retrieved_chunks:
        source = chunk["metadata"].get("source_file", "unknown source")
        context_parts.append(
            f"[Source: {source}]\n{chunk['content']}"
        )

    return "\n\n---\n\n".join(context_parts)
