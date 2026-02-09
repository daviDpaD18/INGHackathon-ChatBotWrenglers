"""
Evaluation script: Compare semantic-only vs hybrid retrieval.
Shows side-by-side comparison of retrieved chunks for multiple queries.
"""

import json
import sys
from pathlib import Path
from typing import List, Dict, Any

sys.path.insert(0, str(Path(__file__).parent))
from rag import RAGPipeline


def evaluate_retrieval():
    """Test retrieval quality on a set of queries."""
    
    # Initialize pipeline
    pipeline = RAGPipeline(llm_provider="gemini", chunk_top_k=5)
    
    # Test queries
    test_queries = [
        "How do I set up PostgreSQL replication?",
        "PostgreSQL replication setup",
        "What are UNIX best practices?",
        "Database backup procedures",
        "How do I configure MySQL?",
        "Disaster recovery planning",
    ]
    
    results = []
    
    for query in test_queries:
        print(f"\n{'='*80}")
        print(f"Query: {query}")
        print('='*80)
        
        # Retrieve chunks (hybrid retrieval enabled)
        chunks = pipeline.retrieve_chunks(query, top_k=5)
        
        print(f"\nTop-5 Retrieved Chunks (Hybrid: Semantic 70% + Keyword 30%):\n")
        
        for chunk in chunks:
            rank = chunk['rank']
            doc = chunk['metadata']['doc_name']
            chunk_id = chunk['metadata']['chunk_id']
            combined = chunk.get('combined_score', 0)
            semantic = chunk.get('semantic_score', 0)
            keyword = chunk.get('keyword_score', 0)
            text = chunk['text'][:100] + "..."
            
            print(f"[{rank}] {doc} - {chunk_id}")
            print(f"    Combined: {combined:.3f} (Semantic: {semantic:.3f} + Keyword: {keyword:.3f})")
            print(f"    Text: {text}\n")
        
        # Store for analysis
        results.append({
            "query": query,
            "chunks": chunks
        })
    
    # Summary analysis
    print("\n" + "="*80)
    print("RETRIEVAL QUALITY SUMMARY")
    print("="*80)
    
    total_keyword_boosted = 0
    total_semantic_boosted = 0
    
    for result in results:
        for chunk in result['chunks']:
            semantic = chunk.get('semantic_score', 0)
            keyword = chunk.get('keyword_score', 0)
            
            if keyword > semantic:
                total_keyword_boosted += 1
            elif semantic > keyword:
                total_semantic_boosted += 1
    
    print(f"\nTotal chunks where:")
    print(f"  - Keyword search ranked higher: {total_keyword_boosted}")
    print(f"  - Semantic search ranked higher: {total_semantic_boosted}")
    
    if total_keyword_boosted > 0:
        print(f"\n✅ Hybrid retrieval is helping! Keyword search recovered {total_keyword_boosted} relevant chunks.")
    else:
        print(f"\n⚠️  Keyword search not helping much (all chunks ranked by semantic scores).")
    
    # Save results
    output_path = Path(__file__).parent / "retrieval_evaluation.json"
    with output_path.open('w', encoding='utf-8') as f:
        json.dump([
            {
                "query": r["query"],
                "chunks": [
                    {
                        "rank": c["rank"],
                        "doc": c["metadata"]["doc_name"],
                        "chunk_id": c["metadata"]["chunk_id"],
                        "combined_score": c.get("combined_score", 0),
                        "semantic_score": c.get("semantic_score", 0),
                        "keyword_score": c.get("keyword_score", 0),
                    }
                    for c in r["chunks"]
                ]
            }
            for r in results
        ], f, indent=2)
    
    print(f"\n📊 Detailed results saved to: {output_path}")


if __name__ == "__main__":
    evaluate_retrieval()
