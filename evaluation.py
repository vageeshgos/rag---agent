"""
Evaluation Suite for RAG Agent

Computes automatic metrics (BLEU, ROUGE-L, BERTScore) and optional LLM-as-a-Judge scores.
"""

import os
import sys
import csv
import json
import argparse
from typing import List, Dict, Optional, Tuple
from dotenv import load_dotenv

load_dotenv()

# Import the RAG graph builder
from rag_graph import build_rag_graph

def run_agent(question: str) -> str:
    """
    Run the RAG agent for a given question and return the answer.
    
    Args:
        question: The question to ask the agent
        
    Returns:
        The agent's answer as a string
    """
    try:
        graph = build_rag_graph()
        result = graph.invoke({
            "question": question,
            "docs": [],
            "doc_sources": [],
            "answer": None
        })
        answer = result.get("answer", "")
        return str(answer).strip() if answer else ""
    except Exception as e:
        print(f"Error running agent: {str(e)}", file=sys.stderr)
        return ""

def compute_bleu(reference: str, prediction: str) -> Optional[float]:
    """Compute BLEU score using NLTK."""
    try:
        import nltk
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        from nltk.tokenize import word_tokenize
        
        # Download required NLTK data if not present
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)
        
        ref_tokens = word_tokenize(reference.lower())
        pred_tokens = word_tokenize(prediction.lower())
        
        smoothing = SmoothingFunction().method1
        score = sentence_bleu([ref_tokens], pred_tokens, smoothing_function=smoothing)
        return score
    except ImportError:
        return None
    except Exception as e:
        print(f"BLEU computation error: {str(e)}", file=sys.stderr)
        return None

def compute_rouge_l(reference: str, prediction: str) -> Optional[float]:
    """Compute ROUGE-L F1 score."""
    try:
        from rouge_score import rouge_scorer
        
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        scores = scorer.score(reference, prediction)
        return scores["rougeL"].fmeasure
    except ImportError:
        return None
    except Exception as e:
        print(f"ROUGE-L computation error: {str(e)}", file=sys.stderr)
        return None

def compute_bertscore(references: List[str], predictions: List[str]) -> Optional[float]:
    """Compute BERTScore F1 mean across samples."""
    try:
        from bert_score import score as bert_score_fn
        
        P, R, F1 = bert_score_fn(
            predictions, 
            references, 
            lang="en",
            rescale_with_baseline=True,
            verbose=False
        )
        return float(F1.mean().item())
    except ImportError:
        return None
    except Exception as e:
        print(f"BERTScore computation error: {str(e)}", file=sys.stderr)
        return None

def llm_judge(question: str, reference: str, prediction: str) -> Optional[Dict]:
    """
    Use LLM-as-a-Judge to score the answer using HuggingFace.
    Returns dict with relevance, grounding, completeness (1-5) and justification.
    """
    try:
        from langchain_community.llms import HuggingFacePipeline
        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
        import torch
        
        hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")
        judge_model = os.getenv("HF_JUDGE_MODEL", "gpt2")  # Use simple model for judging
        
        print(f"[Judge] Loading model {judge_model}...")
        tokenizer = AutoTokenizer.from_pretrained(judge_model, token=hf_token if hf_token else None)
        model = AutoModelForCausalLM.from_pretrained(
            judge_model,
            token=hf_token if hf_token else None,
            dtype=torch.float32,
            low_cpu_mem_usage=True
        )
        model = model.to("cpu")
        
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=150,
            temperature=0.1,
            return_full_text=False,
            device=-1,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
        
        llm = HuggingFacePipeline(pipeline=pipe)
        
        # Simplified prompt for smaller models
        prompt = f"""Rate answer quality 1-5. Q: {question[:100]}. Ref: {reference[:100]}. Ans: {prediction[:200]}. JSON format: relevance, grounding, completeness scores."""

        # HuggingFacePipeline returns string directly
        response = llm.invoke(prompt)
        content = response if isinstance(response, str) else str(response)
        
        # For small models, try to extract numbers from response
        # Look for JSON-like patterns or numbers
        content = content.strip()
        
        # Try to find JSON object
        json_start = content.find('{')
        json_end = content.rfind('}') + 1
        if json_start >= 0 and json_end > json_start:
            content = content[json_start:json_end]
        
        # Remove markdown code blocks if present
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()
        
        try:
            result = json.loads(content)
            # Validate structure
            if all(key in result for key in ["relevance", "grounding", "completeness", "justification"]):
                # Ensure scores are integers in 1-5 range
                for key in ["relevance", "grounding", "completeness"]:
                    result[key] = max(1, min(5, int(result[key])))
                return result
            else:
                # Try to extract numbers if JSON structure is incomplete
                import re
                numbers = re.findall(r'\d+', content)
                if len(numbers) >= 3:
                    return {
                        "relevance": max(1, min(5, int(numbers[0]))),
                        "grounding": max(1, min(5, int(numbers[1]))),
                        "completeness": max(1, min(5, int(numbers[2]))),
                        "justification": "Extracted from model output"
                    }
                print(f"Invalid JSON structure from judge: {result}", file=sys.stderr)
                return None
        except json.JSONDecodeError:
            # Fallback: try to extract numbers from text
            import re
            numbers = re.findall(r'\b([1-5])\b', content)
            if len(numbers) >= 3:
                return {
                    "relevance": int(numbers[0]),
                    "grounding": int(numbers[1]),
                    "completeness": int(numbers[2]),
                    "justification": "Extracted from model output (JSON parse failed)"
                }
            print(f"Failed to parse judge response: {content[:200]}", file=sys.stderr)
            return None
            
    except ImportError:
        return None
    except Exception as e:
        print(f"LLM-as-a-Judge error: {str(e)}", file=sys.stderr)
        return None

def load_eval_samples(csv_path: str) -> List[Dict[str, str]]:
    """Load evaluation samples from CSV."""
    samples = []
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if "question" in row and "reference" in row:
                    samples.append({
                        "question": row["question"].strip(),
                        "reference": row["reference"].strip()
                    })
        return samples
    except FileNotFoundError:
        print(f"Error: File {csv_path} not found.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error reading CSV: {str(e)}", file=sys.stderr)
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG Agent")
    parser.add_argument(
        "--data",
        type=str,
        default="eval_samples.csv",
        help="Path to CSV file with question,reference columns"
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Enable LLM-as-a-Judge evaluation"
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("RAG Agent Evaluation Suite")
    print("=" * 60)
    print(f"\nLoading evaluation samples from: {args.data}")
    
    samples = load_eval_samples(args.data)
    print(f"Loaded {len(samples)} evaluation samples\n")
    
    predictions = []
    bleu_scores = []
    rouge_scores = []
    judge_scores = {"relevance": [], "grounding": [], "completeness": []}
    
    for i, sample in enumerate(samples, 1):
        question = sample["question"]
        reference = sample["reference"]
        
        print(f"[{i}/{len(samples)}] Processing: {question[:50]}...")
        
        # Run agent
        prediction = run_agent(question)
        predictions.append(prediction)
        
        # Compute metrics
        bleu = compute_bleu(reference, prediction)
        if bleu is not None:
            bleu_scores.append(bleu)
        
        rouge = compute_rouge_l(reference, prediction)
        if rouge is not None:
            rouge_scores.append(rouge)
        
        # LLM-as-a-Judge (if enabled)
        if args.judge:
            judge_result = llm_judge(question, reference, prediction)
            if judge_result:
                judge_scores["relevance"].append(judge_result["relevance"])
                judge_scores["grounding"].append(judge_result["grounding"])
                judge_scores["completeness"].append(judge_result["completeness"])
    
    # Compute BERTScore (needs all samples at once)
    references = [s["reference"] for s in samples]
    bertscore = compute_bertscore(references, predictions)
    
    # Save predictions
    output_file = "eval_predictions.csv"
    with open(output_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["question", "reference", "prediction"])
        for sample, pred in zip(samples, predictions):
            writer.writerow([sample["question"], sample["reference"], pred])
    print(f"\n✓ Saved predictions to {output_file}")
    
    # Print summary
    print("\n" + "=" * 60)
    print("=== Automatic Metrics ===")
    print("=" * 60)
    
    bleu_avg = sum(bleu_scores) / len(bleu_scores) if bleu_scores else None
    rouge_avg = sum(rouge_scores) / len(rouge_scores) if rouge_scores else None
    
    print(f"BLEU: {bleu_avg:.4f}" if bleu_avg is not None else "BLEU: n/a")
    print(f"ROUGE-L: {rouge_avg:.4f}" if rouge_avg is not None else "ROUGE-L: n/a")
    print(f"BERTScore F1: {bertscore:.4f}" if bertscore is not None else "BERTScore F1: n/a")
    
    if args.judge:
        print("\n" + "=" * 60)
        print("=== LLM-as-a-Judge (1–5) ===")
        print("=" * 60)
        
        rel_avg = sum(judge_scores["relevance"]) / len(judge_scores["relevance"]) if judge_scores["relevance"] else None
        grd_avg = sum(judge_scores["grounding"]) / len(judge_scores["grounding"]) if judge_scores["grounding"] else None
        cmp_avg = sum(judge_scores["completeness"]) / len(judge_scores["completeness"]) if judge_scores["completeness"] else None
        
        print(f"Relevance: {rel_avg:.2f}" if rel_avg is not None else "Relevance: n/a")
        print(f"Grounding: {grd_avg:.2f}" if grd_avg is not None else "Grounding: n/a")
        print(f"Completeness: {cmp_avg:.2f}" if cmp_avg is not None else "Completeness: n/a")
    
    print("\n" + "=" * 60)
    print("Evaluation complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()

