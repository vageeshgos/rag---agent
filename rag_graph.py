"""
RAG Agent using LangGraph and LangChain

Requirements Met:
- ✓ LangGraph for agent workflow
- ✓ LangChain for RAG (retrieval + generation)
- ✓ ChromaDB for vector storage
- ✓ Hugging Face embeddings (simple model: all-MiniLM-L3-v2)
- ✓ Minimal logging for each step (retrieve → answer)
- ✓ Runs locally in Python script
- ✓ requirements.txt included

Workflow:
1. Retrieve: Search vector store for relevant documents
2. Answer: Generate answer using retrieved context
"""

import os
from typing import TypedDict, List, Optional
from dotenv import load_dotenv

from langgraph.graph import StateGraph, END
from langchain_chroma import Chroma  # type: ignore
from langchain_huggingface import HuggingFaceEmbeddings  # type: ignore
from huggingface_hub import login as hf_login

load_dotenv()

CHROMA_DIR = os.getenv("CHROMA_DIR", ".chroma")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L3-v2")

class RAGState(TypedDict):
    question: str
    docs: List[str]
    doc_sources: List[str]  # Store source file names
    answer: Optional[str]

def get_retriever(k=4):
    try:
        embeddings = HuggingFaceEmbeddings(model=EMBED_MODEL)
        vs = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
        return vs.as_retriever(search_kwargs={"k": k})
    except Exception as e:
        raise RuntimeError(f"Failed to load vector store from {CHROMA_DIR}. Run 'python ingest.py' first. Error: {str(e)}")

def get_llm():
    provider = os.getenv("PROVIDER", "hf").lower()
    ollama_model = os.getenv("OLLAMA_MODEL", "llama3")
    ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
    # Use simple, lightweight model by default
    hf_chat_model = os.getenv("HF_CHAT_MODEL", "gpt2")
    
    if provider == "ollama":
        try:
            try:
                from langchain_ollama import ChatOllama  # type: ignore
            except ImportError:
                from langchain_community.chat_models import ChatOllama
            
            return ChatOllama(
                model=ollama_model,
                base_url=ollama_base_url,
                temperature=0.1,
            )
        except ImportError:
            raise ValueError("Ollama integration not available. Install with: pip install langchain-ollama or langchain-community")
        except Exception as e:
            error_msg = str(e)
            if "connection" in error_msg.lower() or "refused" in error_msg.lower():
                raise ValueError(f"Cannot connect to Ollama at {ollama_base_url}. Make sure Ollama is running. Start it with: ollama serve")
            raise ValueError(f"Failed to initialize Ollama client: {str(e)}")
    elif provider == "hf":
        try:
            from langchain_community.llms import HuggingFacePipeline
            from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
            
            if hf_token:
                try:
                    hf_login(token=hf_token)
                except Exception as login_error:
                    print(f"Warning: HF login failed: {login_error}. Continuing anyway...")
            
            try:
                import torch
                print(f"[LLM: Load] Loading model {hf_chat_model}...")
                tokenizer = AutoTokenizer.from_pretrained(hf_chat_model, token=hf_token)
                
                # Simple device placement - use CPU for simplicity
                device = "cpu"  # Keep it simple - use CPU
                model = AutoModelForCausalLM.from_pretrained(
                    hf_chat_model, 
                    token=hf_token,
                    dtype=torch.float32,  # Use dtype instead of deprecated torch_dtype
                    low_cpu_mem_usage=True
                )
                model = model.to(device)
                print(f"[LLM: Load] Model loaded successfully on {device}")
            except Exception as load_error:
                raise ValueError(f"Failed to load model {hf_chat_model}. Error: {str(load_error)}. Make sure the model name is correct and you have internet access.")
            
            try:
                print("[LLM: Pipeline] Creating text generation pipeline...")
                pipe = pipeline(
                    "text-generation",
                    model=model,
                    tokenizer=tokenizer,
                    max_new_tokens=200,
                    temperature=0.3,  # Lower temperature for more focused answers
                    return_full_text=False,
                    device=-1,  # CPU
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    repetition_penalty=1.2  # Reduce repetition
                )
                print("[LLM: Pipeline] Pipeline created successfully")
            except Exception as pipe_error:
                raise ValueError(f"Failed to create pipeline. Error: {str(pipe_error)}")
            
            try:
                return HuggingFacePipeline(pipeline=pipe)
            except Exception as llm_error:
                raise ValueError(f"Failed to create HuggingFacePipeline. Error: {str(llm_error)}")
        except ImportError as import_error:
            raise ValueError(f"Missing dependencies. Error: {str(import_error)}. Install with: pip install transformers torch")
        except Exception as e:
            raise ValueError(f"Failed to load Hugging Face model. Error: {str(e)}")
    else:
        raise ValueError(f"Unsupported provider: {provider}. Use 'hf' (HuggingFace) or 'ollama'.")

def retrieve(state: RAGState):
    """Step 2: Retrieve relevant documents from vector store"""
    print("[Step: Retrieve] Searching vector store for relevant documents...")
    retriever = get_retriever()
    docs = retriever.invoke(state["question"])
    docs_text = [d.page_content for d in docs]
    # Get source file names from metadata
    doc_sources = [d.metadata.get("source", "Unknown") for d in docs]
    print(f"[Step: Retrieve] Retrieved {len(docs_text)} relevant documents")
    return {**state, "docs": docs_text, "doc_sources": doc_sources}

def answer(state: RAGState):
    """Step 3: Generate answer using retrieved context"""
    from langchain_core.messages import HumanMessage
    
    print("[Step: Answer] Generating answer using LLM...")
    try:
        llm = get_llm()
    except Exception as e:
        raise ValueError(f"Failed to initialize LLM: {str(e)}")
    
    context = "\n\n---\n\n".join(state["docs"]) if state["docs"] else "No relevant context found."
    print(f"[Step: Answer] Using {len(state['docs'])} documents as context")
    
    prompt = f"""Based on the following context, provide a clear and concise answer to the question.

Context:
{context}

Question: {state["question"]}

Answer based on the context above:"""
    
    try:
        provider = os.getenv("PROVIDER", "hf").lower()
        
        if provider == "hf":
            try:
                # HuggingFacePipeline.invoke() returns a string directly
                answer_text = llm.invoke(prompt)
                # Handle both string and dict responses
                if isinstance(answer_text, dict):
                    answer_text = answer_text.get("text", "") or str(answer_text)
                answer_text = str(answer_text).strip()
                
                # Clean up repetitive patterns (common issue with small models like gpt2)
                if answer_text:
                    # Split into sentences and remove duplicates
                    sentences = [s.strip() for s in answer_text.split('.') if s.strip()]
                    seen = set()
                    unique_sentences = []
                    for sent in sentences:
                        sent_lower = sent.lower()[:50]  # Check first 50 chars for duplicates
                        if sent_lower not in seen and len(sent) > 10:
                            seen.add(sent_lower)
                            unique_sentences.append(sent)
                    answer_text = '. '.join(unique_sentences)
                    if answer_text and not answer_text.endswith('.'):
                        answer_text += '.'
                
                if not answer_text:
                    answer_text = "No answer generated. Please check your model configuration."
            except Exception as hf_error:
                raise RuntimeError(f"Hugging Face generation failed: {str(hf_error)}")
        elif provider == "ollama":
            try:
                msg = llm.invoke([HumanMessage(content=prompt)])
                answer_text = msg.content if hasattr(msg, "content") else str(msg)
                if not answer_text or len(str(answer_text).strip()) == 0:
                    answer_text = "No answer generated. Please check your Ollama model."
            except Exception as ollama_error:
                error_msg = str(ollama_error)
                if "connection" in error_msg.lower() or "refused" in error_msg.lower():
                    raise RuntimeError(f"Cannot connect to Ollama. Make sure Ollama is running at {os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')}")
                raise RuntimeError(f"Ollama generation failed: {str(ollama_error)}")
        else:
            raise ValueError(f"Unsupported provider: {provider}. Use 'hf' (HuggingFace) or 'ollama'.")
        
        answer_text = str(answer_text).strip()
        if not answer_text:
            answer_text = "No answer could be generated. Please try again or check your configuration."
        
        print(f"[Step: Answer] Answer generated ({len(answer_text)} characters)")
        return {**state, "answer": answer_text}
    except (ValueError, RuntimeError):
        raise
    except Exception as e:
        error_msg = str(e)
        if "401" in error_msg or "authentication" in error_msg.lower():
            raise ValueError("API authentication failed. Please check your API key.")
        if "402" in error_msg or "credits" in error_msg.lower():
            raise ValueError(
                "Insufficient API credits. Solutions:\n"
                "1. Use HuggingFace (free): Set PROVIDER=hf in .env file (no credits needed)\n"
                "2. Use Ollama locally: Set PROVIDER=ollama (completely free, runs locally)"
            )
        if "400" in error_msg or "bad request" in error_msg.lower():
            raise ValueError(f"Bad request error. Check your API key and model name. Error: {error_msg}")
        raise RuntimeError(f"Failed to generate answer: {error_msg}")

def build_rag_graph():
    """Build RAG workflow using LangGraph"""
    print("[Workflow: Build] Creating RAG graph with LangGraph...")
    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("answer", answer)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", END)
    print("[Workflow: Build] RAG graph created successfully")
    return graph.compile()

if __name__ == "__main__":
    os.environ["PROVIDER"] = "hf"
    rag = build_rag_graph()
    result = rag.invoke({"question": "What is machine learning?", "docs": [], "doc_sources": [], "answer": None})
    print("\nFinal Answer:")
    print(result["answer"])
