import os
import glob
from dotenv import load_dotenv

# Import with error handling for scipy compatibility issues
try:
    from langchain_community.docstore.document import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_chroma import Chroma  # type: ignore
    from langchain_huggingface import HuggingFaceEmbeddings  # type: ignore
except ImportError as e:
    print(f"Import error: {e}")
    print("Try running: pip install --upgrade scipy numpy scikit-learn")
    raise

load_dotenv()

CHROMA_DIR = os.getenv("CHROMA_DIR", ".chroma")
DATA_DIR = os.getenv("DATA_DIR", "data")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L3-v2")

def load_docs(data_dir):
    docs = []
    for path in sorted(glob.glob(os.path.join(data_dir, "*.txt"))):
        with open(path, "r", encoding="utf-8") as f:
            content = f.read().strip()
        if content:
            docs.append(Document(page_content=content, metadata={"source": os.path.basename(path)}))
    return docs

def ingest_documents():
    """Ingest documents and create vector store"""
    print("[Ingest: Load] Loading documents from data directory...")
    docs = load_docs(DATA_DIR)
    if not docs:
        print(f"[Ingest: Load] No .txt files found in {DATA_DIR}")
        return {"chunks": 0, "files": 0}
    
    print(f"[Ingest: Split] Splitting {len(docs)} documents into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
    chunks = splitter.split_documents(docs)
    
    print(f"[Ingest: Split] Created {len(chunks)} chunks from {len(docs)} files")
    
    print(f"[Ingest: Embed] Creating embeddings using {EMBED_MODEL}...")
    embeddings = HuggingFaceEmbeddings(model=EMBED_MODEL)
    Chroma.from_documents(chunks, embedding=embeddings, persist_directory=CHROMA_DIR)
    
    print(f"[Ingest: Save] Vector store saved to {CHROMA_DIR}")
    return {"chunks": len(chunks), "files": len(docs)}

if __name__ == "__main__":
    ingest_documents()
