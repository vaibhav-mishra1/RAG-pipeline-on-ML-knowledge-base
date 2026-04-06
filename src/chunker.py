from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def split_documents(
    documents: list[Document],
    chunk_size: int = 600,
    chunk_overlap: int = 100
) -> list[Document]:
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    print(f"[INFO] Split {len(documents)} document(s) into {len(chunks)} chunks")
    print(f"       chunk_size={chunk_size}, chunk_overlap={chunk_overlap}")

    # an example 
    if chunks:
        print(f"\n  Example chunk from '{chunks[0].metadata.get('source_file', 'unknown')}':")
        print(f"  ---")
        print(f"  {chunks[0].page_content[:250]}...")
        print(f"  ---")
        print(f"  Length: {len(chunks[0].page_content)} chars")

    return chunks

if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from document_loader import load_all_documents

    base_dir = Path(__file__).parent.parent
    docs = load_all_documents(str(base_dir / "data" / "docs"))
    chunks = split_documents(docs)
    print(f"\nTotal chunks created: {len(chunks)}")
