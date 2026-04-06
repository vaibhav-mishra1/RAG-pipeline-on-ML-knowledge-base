import os
import uuid
import numpy as np
import chromadb
from langchain_core.documents import Document


class VectorStore:

    def __init__(
        self,
        persist_directory: str = "../data/vector_store",
        collection_name: str = "rag_documents"
    ):

        os.makedirs(persist_directory, exist_ok=True)

        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection_name = collection_name

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        existing_count = self.collection.count()
        print(f"[INFO] Vector store ready. Collection: '{collection_name}'")
        print(f"[INFO] Documents already in collection: {existing_count}")

    def is_empty(self) -> bool:
        return self.collection.count() == 0

    def add_chunks(self, chunks: list[Document], embeddings: np.ndarray):
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatch: {len(chunks)} chunks but {len(embeddings)} embeddings."
            )

        print(f"[INFO] Storing {len(chunks)} chunks in vector store...")

        ids = []
        documents_text = []
        embeddings_list = []
        metadatas = []

        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            chunk_id = f"chunk_{uuid.uuid4().hex[:8]}_{i}"
            ids.append(chunk_id)

            documents_text.append(chunk.page_content)

            embeddings_list.append(embedding.tolist())

            meta = {}
            for key, value in chunk.metadata.items():
                if isinstance(value, (str, int, float, bool)):
                    meta[key] = value
            meta["chunk_index"] = i
            metadatas.append(meta)

        self.collection.add(
            ids=ids,
            documents=documents_text,
            embeddings=embeddings_list,
            metadatas=metadatas
        )

        print(f"[INFO] ✓ Stored! Total chunks in collection: {self.collection.count()}")

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[dict]:

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k
        )

        retrieved = []

        for i, (doc_text, metadata, distance) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        )):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score: 1 = identical, 0 = unrelated
            similarity = 1 - (distance / 2)

            retrieved.append({
                "content": doc_text,
                "metadata": metadata,
                "similarity_score": round(similarity, 4),
                "rank": i + 1
            })

        return retrieved

    def clear(self):
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        print("[INFO] Vector store cleared.")


if __name__ == "__main__":
    from pathlib import Path
    vs = VectorStore(persist_directory=str(Path(__file__).parent.parent / "data" / "vector_store"))
    print(f"Documents in store: {vs.collection.count()}")
