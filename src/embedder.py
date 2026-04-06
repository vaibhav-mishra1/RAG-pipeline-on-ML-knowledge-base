import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document


class Embedder:

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):

        print(f"[INFO] Loading embedding model: {model_name}")
        print("       (First time may take a minute to download ~80MB)")

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()

        print(f"[INFO] Model ready! Embedding size: {self.embedding_dim} dimensions")

    def embed_texts(self, texts: list[str]) -> np.ndarray:

        print(f"[INFO] Generating embeddings for {len(texts)} texts...")
        embeddings = self.model.encode(texts, show_progress_bar=True)
        print(f"[INFO] Done! Embeddings shape: {embeddings.shape}")
        return embeddings

    def embed_query(self, query: str) -> np.ndarray:

        embedding = self.model.encode([query])
        return embedding[0]


def get_texts_from_chunks(chunks: list[Document]) -> list[str]:

    return [chunk.page_content for chunk in chunks]


if __name__ == "__main__":
    embedder = Embedder()

    # Test with a couple of sample sentences
    test_texts = [
        "Machine learning is a subset of AI.",
        "Neural networks are inspired by the human brain.",
        "The stock market went up today."
    ]

    embeddings = embedder.embed_texts(test_texts)
    print(f"\nEmbedding for first text: {embeddings[0][:5]}... (showing first 5 of 384)")
    print(f"Shape: {embeddings.shape}")

    # Test single query embedding
    query_vec = embedder.embed_query("What is AI?")
    print(f"\nQuery embedding shape: {query_vec.shape}")
