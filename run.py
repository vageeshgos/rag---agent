import os
import sys
from dotenv import load_dotenv
from rag_graph import build_rag_graph

load_dotenv()

CHROMA_DIR = os.getenv("CHROMA_DIR", ".chroma")

def run_once(question: str):
    try:
        graph = build_rag_graph()
        initial_state = {
            "question": question,
            "docs": [],
            "doc_sources": [],
            "answer": None
        }
        result = graph.invoke(initial_state)
        print("\n" + "="*60)
        print("QUESTION:", question)
        print("="*60)
        print("\nRETRIEVED DOCUMENTS:", len(result.get("docs", [])))
        print("\nANSWER:")
        print(result.get("answer", "No answer generated"))
        print("="*60)
        return result
    except Exception as e:
        print(f"\nError: {str(e)}")
        return None

def main():
    if not os.path.isdir(CHROMA_DIR) or not os.listdir(CHROMA_DIR):
        print(f"Warning: No vector store found in {CHROMA_DIR}")
        print("Run 'python ingest.py' first to build the vector store")
        print()

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:]).strip()
        run_once(question)
    else:
        print("RAG Q&A Agent - Interactive Mode")
        print("Type your question (or 'exit' to quit)")
        print()
        while True:
            try:
                question = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break
            if not question or question.lower() in {"exit", "quit", "q"}:
                print("Goodbye!")
                break
            run_once(question)
            print()

if __name__ == "__main__":
    main()
