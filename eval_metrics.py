"""
Metrics-based evaluation: Score retrieval quality against expected results.
Create a ground-truth test set and measure precision/recall.
"""

import json
import sys
from pathlib import Path
from typing import List, Dict, Any

sys.path.insert(0, str(Path(__file__).parent))
from rag import RAGPipeline


# Ground truth: For each query, which chunks should be in top-5?
GROUND_TRUTH = {
    "How do I set up PostgreSQL replication?": {
        "required_docs": ["pg_UNIX_print.pdf"],
        "required_keywords": ["replication", "postgresql"],
        "expect_top_k": 3,  # should appear in top-3
    },
    "What are UNIX best practices?": {
        "required_docs": ["ao_UNIX_print.pdf"],
        "required_keywords": ["unix", "practice", "best"],
        "expect_top_k": 3,
    },
    "Database backup":  {
        "required_docs": ["pg_UNIX_print.pdf", "mr_print.pdf"],
        "required_keywords": ["backup", "database"],
        "expect_top_k": 5,
    },
}


def evaluate_with_metrics():
    """Measure retrieval quality: precision, recall, MRR."""
    
    pipeline = RAGPipeline(llm_provider="gemini", chunk_top_k=5)
    
    metrics = {
        "total_queries": 0,
        "correct_top1": 0,
        "correct_in_top3": 0,
        "correct_in_top5": 0,
        "avg_mrr": 0.0,  # Mean Reciprocal Rank
        "details": []
    }
    
    for query, ground_truth in GROUND_TRUTH.items():
        print(f"\n{'='*80}")
        print(f"Query: {query}")
        print('='*80)
        
        chunks = pipeline.retrieve_chunks(query, top_k=5)
        
        # Check relevance
        top1_relevant = False
        first_relevant_rank = None
        relevant_count = 0
        
        for chunk in chunks:
            doc = chunk['metadata']['doc_name']
            text = chunk['text'].lower()
            
            # Check if document matches
            doc_match = any(d in doc for d in ground_truth["required_docs"])
            
            # Check if keywords present
            keyword_match = any(kw in text for kw in ground_truth["required_keywords"])
            
            is_relevant = doc_match or keyword_match
            
            if is_relevant:
                relevant_count += 1
                if first_relevant_rank is None:
                    first_relevant_rank = chunk['rank']
                if chunk['rank'] == 1:
                    top1_relevant = True
            
            status = "✅" if is_relevant else "❌"
            print(f"  [{chunk['rank']}] {status} {doc}")
        
        # Update metrics
        metrics["total_queries"] += 1
        if top1_relevant:
            metrics["correct_top1"] += 1
        if first_relevant_rank and first_relevant_rank <= 3:
            metrics["correct_in_top3"] += 1
        if first_relevant_rank and first_relevant_rank <= 5:
            metrics["correct_in_top5"] += 1
        
        if first_relevant_rank:
            mrr = 1.0 / first_relevant_rank
            metrics["avg_mrr"] += mrr
        
        metrics["details"].append({
            "query": query,
            "relevant_chunks_found": relevant_count,
            "first_relevant_rank": first_relevant_rank,
        })
        
        print(f"\n  Result: {relevant_count}/5 chunks relevant | First relevant at rank {first_relevant_rank or 'N/A'}")
    
    # Calculate averages
    if metrics["total_queries"] > 0:
        metrics["avg_mrr"] /= metrics["total_queries"]
        metrics["top1_precision"] = metrics["correct_top1"] / metrics["total_queries"]
        metrics["top3_precision"] = metrics["correct_in_top3"] / metrics["total_queries"]
        metrics["top5_precision"] = metrics["correct_in_top5"] / metrics["total_queries"]
    
    # Print summary
    print("\n" + "="*80)
    print("RETRIEVAL QUALITY METRICS")
    print("="*80)
    print(f"\nPrecision@1:  {metrics['top1_precision']:.1%}")
    print(f"Precision@3:  {metrics['top3_precision']:.1%}")
    print(f"Precision@5:  {metrics['top5_precision']:.1%}")
    print(f"Mean Reciprocal Rank (MRR): {metrics['avg_mrr']:.3f}")
    
    # Save metrics
    output_path = Path(__file__).parent / "retrieval_metrics.json"
    with output_path.open('w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\n📊 Metrics saved to: {output_path}")
    
    # Interpretation
    print("\n" + "="*80)
    print("INTERPRETATION")
    print("="*80)
    if metrics['top1_precision'] > 0.6:
        print("✅ Top-1 retrieval is strong")
    else:
        print("⚠️  Top-1 retrieval needs improvement (consider increasing chunk_top_k or adjusting weights)")
    
    if metrics['top5_precision'] > 0.8:
        print("✅ Top-5 retrieval is solid")
    else:
        print("⚠️  Top-5 retrieval missing relevant chunks")
    
    if metrics['avg_mrr'] > 0.5:
        print("✅ Relevant results appear early in ranking")
    else:
        print("⚠️  Relevant results are being ranked too low")


if __name__ == "__main__":
    evaluate_with_metrics()
