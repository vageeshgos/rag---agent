# RAG Q&A Agent

A Retrieval-Augmented Generation (RAG) system that answers questions using your documents. Built with LangChain, LangGraph, and ChromaDB.

## Features

- Document ingestion and vector storage
- Semantic search and retrieval
- Question answering with LLM providers (Hugging Face, Ollama)
- Web interface (Streamlit) and command-line interface
- Comprehensive evaluation suite with multiple metrics (BLEU, ROUGE-L, BERTScore, LLM-as-a-Judge)
- Simple and extensible architecture

## Requirements

- Python 3.8+
- Hugging Face token (optional for public models) or Ollama installed locally

## Installation

1. Clone or download this repository

2. Create a virtual environment:
```bash
python -m venv .venv
```

3. Activate the virtual environment:

On Windows:
```bash
.venv\Scripts\activate
```

On Linux/Mac:
```bash
source .venv/bin/activate
```

4. Install dependencies:
```bash
pip install -r requirements.txt
```

5. Create `.env` file:
```bash
cp .env.example .env
```

6. Edit `.env` and add your API key:

For Hugging Face (default, token optional for public models):
```
PROVIDER=hf
HUGGINGFACEHUB_API_TOKEN=your_token_here
HF_CHAT_MODEL=gpt2
```
Note: Using simple models (gpt2) by default for faster local execution. You can change to larger models if needed.

For Ollama (local, no API key needed):
```
PROVIDER=ollama
OLLAMA_MODEL=llama3
OLLAMA_BASE_URL=http://localhost:11434
```

## Usage

### Step 1: Prepare Documents

Place your `.txt` files in the `./data` directory.

### Step 2: Build Vector Store

```bash
python ingest.py
```

This will:
- Load all `.txt` files from the `data` directory
- Split them into chunks
- Create embeddings
- Store in ChromaDB vector database

### Step 3: Run the Application

**Web Interface:**
```bash
streamlit run app.py
```

**Command Line:**
```bash
python run.py "Your question here"
```

**Interactive Mode:**
```bash
python run.py
```

### Step 4: Evaluate the Agent (Optional)

The evaluation suite allows you to measure the agent's performance using multiple metrics:

**Basic Evaluation (Automatic Metrics):**
```bash
python evaluation.py --data eval_samples.csv
```

This computes:
- **BLEU**: Measures n-gram overlap between reference and generated answers
- **ROUGE-L**: Measures longest common subsequence (LCS) based F1 score
- **BERTScore**: Semantic similarity using BERT embeddings

**With LLM-as-a-Judge:**
```bash
python evaluation.py --data eval_samples.csv --judge
```

This additionally computes:
- **Relevance**: How well the answer addresses the question (1-5 scale)
- **Grounding**: How well the answer is supported by context (1-5 scale)
- **Completeness**: How complete the answer is compared to reference (1-5 scale)

The evaluation results are saved to `eval_predictions.csv` with columns: `question`, `reference`, `prediction`.

## Project Structure

```
rag-agent/
├── app.py              # Streamlit web interface
├── ingest.py           # Document ingestion and vector store creation
├── rag_graph.py        # RAG pipeline with LangGraph
├── run.py              # Command-line interface
├── evaluation.py       # Evaluation suite with metrics
├── eval_samples.csv    # Sample questions and references for evaluation
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variables template
├── data/               # Place your .txt files here
└── .chroma/            # Vector store (created after ingestion)
```

## Configuration

Environment variables (set in `.env`):

- `PROVIDER`: `hf` (default) or `ollama`
- `OLLAMA_MODEL`: Model name (default: `llama3`) - Run `ollama list` to see available models
- `OLLAMA_BASE_URL`: Ollama server URL (default: `http://localhost:11434`)
- `HUGGINGFACEHUB_API_TOKEN`: Your Hugging Face token (optional for public models)
- `HF_CHAT_MODEL`: Model name for main agent (default: `gpt2`)
- `HF_JUDGE_MODEL`: Model name for LLM-as-a-Judge evaluation (default: `gpt2`)
- `CHROMA_DIR`: Vector store directory (default: `.chroma`)
- `DATA_DIR`: Documents directory (default: `data`)
- `EMBED_MODEL`: Embedding model (default: `sentence-transformers/all-MiniLM-L3-v2`)

### Setting up Ollama

1. Install Ollama from https://ollama.ai/
2. Download a model: `ollama pull llama3` (or `mistral`, `codellama`, etc.)
3. Make sure Ollama is running: `ollama serve`
4. Select "ollama" as provider in the UI

## How It Works

### RAG Pipeline Architecture

The system follows a standard RAG (Retrieval-Augmented Generation) workflow:

1. **Ingestion**: 
   - Documents are loaded from the `data` directory
   - Text is split into chunks (600 chars with 80 char overlap) for better context handling
   - Each chunk is embedded using HuggingFace sentence transformers
   - Embeddings are stored in ChromaDB vector database

2. **Storage**: 
   - Vector embeddings are persisted in `.chroma` directory
   - Metadata (source file names) is stored with each chunk for traceability

3. **Retrieval**: 
   - User question is embedded using the same embedding model
   - Similarity search finds the most relevant document chunks
   - Top-k chunks are retrieved as context

4. **Generation**: 
   - Retrieved context is combined with the question in a prompt
   - LLM (HuggingFace or Ollama) generates an answer based on the context
   - Answer is post-processed to remove repetition and improve quality

### Evaluation Approach

The evaluation suite uses multiple metrics to assess answer quality:

**Automatic Metrics:**
- **BLEU (Bilingual Evaluation Understudy)**: Measures precision of n-gram matches between reference and generated text. Uses NLTK with smoothing to handle short answers.
- **ROUGE-L (Recall-Oriented Understudy for Gisting Evaluation)**: Measures F1 score based on longest common subsequence (LCS), capturing both precision and recall.
- **BERTScore**: Uses contextualized BERT embeddings to compute semantic similarity, going beyond surface-level n-gram matching.

**LLM-as-a-Judge (Optional):**
- Uses a separate HuggingFace model to evaluate answers on three dimensions:
  - **Relevance** (1-5): How well the answer addresses the question
  - **Grounding** (1-5): How well the answer is supported by retrieved context
  - **Completeness** (1-5): How complete the answer is compared to the reference
- Includes fallback parsing for smaller models that may not generate perfect JSON

**Evaluation Workflow:**
1. Loads question-reference pairs from CSV
2. Runs the RAG agent for each question
3. Computes all available metrics
4. Aggregates results and prints summary statistics
5. Saves predictions to `eval_predictions.csv` for further analysis

## Troubleshooting

- **"No vector store found"**: Run `python ingest.py` first to create the vector database
- **"API key missing"**: Set your API key in `.env` or in the UI sidebar (optional for public HuggingFace models)
- **"No documents found"**: Add `.txt` files to the `data` directory before running ingestion
- **Import errors**: Make sure virtual environment is activated and dependencies are installed (`pip install -r requirements.txt`)
- **"Insufficient API credits"**: This error should not occur with HuggingFace or Ollama (both are free). If you see this, make sure `PROVIDER=hf` in your `.env` file.
- **Evaluation metrics show "n/a"**: Some metrics require additional packages. Install missing dependencies: `pip install nltk rouge-score bert-score`
- **LLM-as-a-Judge returns poor scores**: Small models like `gpt2` have limited JSON generation. Try setting `HF_JUDGE_MODEL` to a larger model in `.env`
- **Model loading errors**: Ensure you have internet access for downloading models, or use Ollama for local models

## License

This project is provided as-is for educational and demonstration purposes.
