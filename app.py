import os
import time
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

try:
    from ingest import ingest_documents
    from rag_graph import build_rag_graph
except Exception as e:
    import sys
    print(f"Error importing modules: {str(e)}", file=sys.stderr)
    raise

st.set_page_config(page_title="RAG Q&A Agent", layout="wide")
st.title("RAG Q&A Agent")

st.sidebar.header("Settings")
provider = st.sidebar.selectbox("Provider", ["hf", "ollama"], index=0)

st.sidebar.subheader("API Configuration")
if provider == "ollama":
    st.sidebar.info("Ollama runs locally. Make sure Ollama is installed and running.")
    model_name = st.sidebar.text_input(
        "Model", 
        value=os.getenv("OLLAMA_MODEL", "llama3"),
        help="Example: llama3, mistral, codellama. Run 'ollama list' to see available models"
    )
    os.environ["OLLAMA_MODEL"] = model_name
    base_url = st.sidebar.text_input(
        "Ollama Base URL",
        value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        help="Default: http://localhost:11434"
    )
    os.environ["OLLAMA_BASE_URL"] = base_url
    api_key = "ollama"
else:
    api_key = st.sidebar.text_input(
        "Hugging Face Token", 
        value=os.getenv("HUGGINGFACEHUB_API_TOKEN", ""),
        type="password",
        help="Get your token from https://huggingface.co/settings/tokens (optional for public models)"
    )
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = api_key
    model_name = st.sidebar.text_input(
        "Model", 
        value=os.getenv("HF_CHAT_MODEL", "gpt2"),
        help="Example: gpt2 (simple), distilgpt2 (smaller), or larger models like HuggingFaceH4/zephyr-7b-beta"
    )
    os.environ["HF_CHAT_MODEL"] = model_name

st.sidebar.markdown("---")
st.sidebar.subheader("Vector Store")
chroma_dir = st.sidebar.text_input("Chroma Directory", value=os.getenv("CHROMA_DIR", ".chroma"))
data_dir = st.sidebar.text_input("Data Directory", value=os.getenv("DATA_DIR", "./data"))

if st.sidebar.button("Rebuild Vector Store"):
    os.environ["CHROMA_DIR"] = chroma_dir
    os.environ["DATA_DIR"] = data_dir
    with st.spinner("Ingesting documents..."):
        try:
            info = ingest_documents()
            st.success(f"Success! Processed {info.get('files', 0)} files into {info.get('chunks', 0)} chunks.")
        except Exception as e:
            st.error(f"Error: {str(e)}")

if provider == "hf" and not api_key:
    st.sidebar.info("Hugging Face token is optional for public models")
elif provider == "ollama":
    st.sidebar.info("Ollama: No API key needed. Make sure Ollama is running locally.")

os.environ["PROVIDER"] = provider
os.environ["CHROMA_DIR"] = chroma_dir

def get_graph():
    try:
        return build_rag_graph()
    except Exception as e:
        error_msg = str(e)
        if "vector store" in error_msg.lower() or "chroma" in error_msg.lower():
            st.error(f"Vector store error: {error_msg}")
            st.info("Please click 'Rebuild Vector Store' button in the sidebar first.")
        else:
            raise
        return None

st.subheader("Ask a Question")
question = st.text_input("Enter your question:", "What is machine learning?")

if st.button("Ask", type="primary"):
    if not question.strip():
        st.error("Please enter a question")
    elif provider == "hf" and not api_key:
        # HF token is optional for public models, but warn user
        st.warning("No Hugging Face token provided. Some models may require authentication.")
    else:
        try:
            graph = get_graph()
            if graph is None:
                st.error("Failed to initialize RAG graph. Please check your configuration.")
            else:
                start = time.time()
                with st.spinner("Processing your question..."):
                    result = graph.invoke({
                        "question": question.strip(),
                        "docs": [],
                        "doc_sources": [],
                        "answer": None
                    })
                elapsed = time.time() - start
                
                st.success(f"Completed in {elapsed:.2f} seconds")
                
                # Show only the final answer, not individual documents
                st.subheader("Answer")
                answer = result.get("answer", "No answer generated")
                st.write(answer)
                
                # Show unique source documents with file names
                if result.get("docs"):
                    docs = result.get("docs", [])
                    sources = result.get("doc_sources", [])
                    
                    # Remove duplicates based on content
                    seen_content = set()
                    unique_docs = []
                    unique_sources = []
                    
                    for doc, source in zip(docs, sources):
                        # Use first 100 chars as key to identify duplicates
                        content_key = doc[:100].strip().lower()
                        if content_key not in seen_content:
                            seen_content.add(content_key)
                            unique_docs.append(doc)
                            unique_sources.append(source)
                    
                    if unique_docs:
                        with st.expander(f"📄 Source Documents ({len(unique_docs)} unique)"):
                            for i, (doc, source) in enumerate(zip(unique_docs, unique_sources), 1):
                                st.write(f"**📄 {source}**")
                                st.write(doc[:300] + "..." if len(doc) > 300 else doc)
                                if i < len(unique_docs):
                                    st.markdown("---")
            
        except ValueError as e:
            st.error(f"Configuration Error: {str(e)}")
        except RuntimeError as e:
            st.error(f"Runtime Error: {str(e)}")
        except Exception as e:
            st.error(f"Unexpected Error: {str(e)}")
            st.info("Please check your API key, vector store, and try again.")
