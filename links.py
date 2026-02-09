"""
Useful Links recommendation module.
Uses TF-IDF semantic matching to recommend relevant links based on user queries.
"""

import json
from typing import List, Dict, Any, Optional
from pathlib import Path
import numpy as np

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    raise ImportError("sklearn is required. Install with: pip install scikit-learn")


LINKS_PATH = Path(__file__).parent / "Usefull_links.json"


def load_links() -> List[Dict[str, Any]]:
    """Load useful links from JSON file."""
    if not LINKS_PATH.exists():
        return []
    
    with LINKS_PATH.open('r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Handle nested structure
    if isinstance(data, dict) and 'useful_links' in data:
        return data['useful_links']
    elif isinstance(data, list):
        return data
    return []


def _link_to_text(link: Dict[str, Any]) -> str:
    """Convert link record to searchable text."""
    parts = [
        link.get("name", ""),
        link.get("description", ""),
    ]
    return " . ".join([p for p in parts if p.strip()])


def build_tfidf_index(links: List[Dict[str, Any]]):
    """Build TF-IDF vectorizer and matrix from links corpus."""
    if not links:
        return None, None
    
    texts = [_link_to_text(link) for link in links]
    vectorizer = TfidfVectorizer(
        stop_words='english',
        max_features=1000,
        ngram_range=(1, 2),
        min_df=1
    )
    X = vectorizer.fit_transform(texts)
    return vectorizer, X


def recommend_links(
    query: str,
    top_k: int = 3,
    links: Optional[List[Dict[str, Any]]] = None,
    min_score: float = 0.05
) -> List[Dict[str, Any]]:
    """
    Recommend useful links based on query relevance (TF-IDF + cosine similarity).
    
    Args:
        query: User question or topic.
        top_k: Number of recommendations to return.
        links: Optional list of link dicts (uses file if None).
        min_score: Minimum relevance score to include (0–1).
    
    Returns:
        List of dicts: {"link": {...}, "score": float}
    """
    if links is None:
        links = load_links()
    
    if not links:
        return []
    
    vectorizer, X = build_tfidf_index(links)
    
    if vectorizer is None or X is None:
        return []
    
    # Vectorize query
    q_vec = vectorizer.transform([query])
    scores = cosine_similarity(q_vec, X).ravel()
    
    # Sort and filter
    indices = np.argsort(-scores)
    results = []
    
    for idx in indices:
        if len(results) >= top_k:
            break
        
        score = float(scores[idx])
        if score < min_score:
            continue
        
        link = links[idx]
        results.append({
            "link": link,
            "score": score
        })
    
    return results


def format_link_recommendation(rec: Dict[str, Any]) -> str:
    """Pretty-print a single link recommendation."""
    link = rec["link"]
    score = rec["score"]
    
    return (
        f"  🔗 **{link['name']}** — relevance: {score:.0%}\n"
        f"     {link.get('description', '')}\n"
        f"     [{link['link']}]({link['link']})"
    )


def list_links() -> List[Dict[str, Any]]:
    """List all available useful links."""
    return load_links()


def add_link(name: str, description: str, link: str) -> Dict[str, Any]:
    """
    Add a new useful link to the database.
    
    Args:
        name: Link name/title.
        description: Brief description of the link.
        link: URL.
    
    Returns:
        The created link dict.
    """
    links = load_links()
    
    new_link = {
        "name": name,
        "description": description,
        "link": link
    }
    
    links.append(new_link)
    
    # Save back to JSON
    with LINKS_PATH.open('w', encoding='utf-8') as f:
        json.dump({"useful_links": links}, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Added link: {name}")
    return new_link


if __name__ == "__main__":
    # Test the recommendation
    test_queries = [
        "How do I check alerts?",
        "Where is the standby calendar?",
        "monitoring dashboard",
        "authorization access"
    ]
    
    print("Testing link recommendations:\n")
    for query in test_queries:
        print(f"Query: {query}")
        recs = recommend_links(query, top_k=2)
        if recs:
            for rec in recs:
                print(format_link_recommendation(rec))
        else:
            print("  No matching links found")
        print()
