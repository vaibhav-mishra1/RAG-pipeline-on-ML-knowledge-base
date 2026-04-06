import os
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document


def load_all_documents(docs_directory: str) -> list[Document]:

    all_documents = []
    docs_path = Path(docs_directory)

    if not docs_path.exists():
        print(f"[ERROR] Directory not found: {docs_directory}")
        return []

    txt_files = list(docs_path.glob("**/*.txt"))
    pdf_files = list(docs_path.glob("**/*.pdf"))
    all_files = txt_files + pdf_files

    print(f"[INFO] Found {len(all_files)} files: {len(txt_files)} TXT, {len(pdf_files)} PDF")

    for file_path in all_files:
        print(f"\n  Loading: {file_path.name} ...")
        try:
            if file_path.suffix.lower() == ".pdf":
                loader = PyPDFLoader(str(file_path))
            else:
                loader = TextLoader(str(file_path), encoding="utf-8")

            documents = loader.load()

            for doc in documents:
                doc.metadata["source_file"] = file_path.name
                doc.metadata["file_type"] = file_path.suffix.lower()

            all_documents.extend(documents)
            print(f"  ✓ Loaded {len(documents)} chunk(s) from {file_path.name}")

        except Exception as e:
            print(f"  ✗ Error loading {file_path.name}: {e}")

    print(f"\n[INFO] Total documents loaded: {len(all_documents)}")
    return all_documents

if __name__ == "__main__":
    base_dir = Path(__file__).parent.parent  # goes up from src/ to rag_project/
    docs_dir = base_dir / "data" / "docs"

    docs = load_all_documents(str(docs_dir))
    print(f"\nFirst document preview:")
    if docs:
        print(docs[0].page_content[:300])
        print("Metadata:", docs[0].metadata)
