"""
Incidents module - Search and recommend related past incidents.
Uses TF-IDF semantic matching on incident descriptions.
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


INCIDENTS_PATH = Path(__file__).parent / "incidents.json"


def load_incidents() -> List[Dict[str, Any]]:
    """Load incidents from JSON file."""
    if not INCIDENTS_PATH.exists():
        return []
    
    with INCIDENTS_PATH.open('r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Handle both list and nested structure
    if isinstance(data, list):
        return data
    elif isinstance(data, dict) and 'incidents' in data:
        return data['incidents']
    return []


def _incident_to_text(incident: Dict[str, Any]) -> str:
    """Convert incident record to searchable text."""
    parts = [
        incident.get("description", ""),
        incident.get("assignTo", ""),
        incident.get("incidentState", ""),
    ]
    return " . ".join([p for p in parts if p and str(p).strip()])


def build_tfidf_index(incidents: List[Dict[str, Any]]):
    """Build TF-IDF vectorizer and matrix from incidents corpus."""
    if not incidents:
        return None, None
    
    texts = [_incident_to_text(inc) for inc in incidents]
    vectorizer = TfidfVectorizer(
        stop_words='english',
        max_features=1000,
        ngram_range=(1, 2),
        min_df=1
    )
    X = vectorizer.fit_transform(texts)
    return vectorizer, X


def recommend_incidents(
    query: str,
    top_k: int = 3,
    incidents: Optional[List[Dict[str, Any]]] = None,
    min_score: float = 0.05
) -> List[Dict[str, Any]]:
    """
    Recommend related incidents based on query relevance (TF-IDF + cosine similarity).
    
    Args:
        query: User question or topic.
        top_k: Number of recommendations to return.
        incidents: Optional list of incident dicts (uses file if None).
        min_score: Minimum relevance score to include (0–1).
    
    Returns:
        List of dicts: {"incident": {...}, "score": float}
    """
    if incidents is None:
        incidents = load_incidents()
    
    if not incidents:
        return []
    
    vectorizer, X = build_tfidf_index(incidents)
    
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
        
        incident = incidents[idx]
        results.append({
            "incident": incident,
            "score": score
        })
    
    return results


def search_incidents(
    keyword: str,
    incidents: Optional[List[Dict[str, Any]]] = None
) -> List[Dict[str, Any]]:
    """
    Simple keyword search in incident descriptions.
    
    Args:
        keyword: Search term
        incidents: Optional list of incidents
    
    Returns:
        List of matching incidents
    """
    if incidents is None:
        incidents = load_incidents()
    
    if not keyword:
        return incidents
    
    keyword_lower = keyword.lower()
    results = []
    
    for inc in incidents:
        description = inc.get("description", "").lower()
        assignee = inc.get("assignTo", "").lower()
        
        if keyword_lower in description or keyword_lower in assignee:
            results.append(inc)
    
    return results


def list_incidents() -> List[Dict[str, Any]]:
    """List all incidents."""
    return load_incidents()


def format_incident(incident: Dict[str, Any], score: Optional[float] = None) -> str:
    """Format a single incident for display."""
    inc_id = incident.get("id", "Unknown")
    description = incident.get("description", "No description")
    assignee = incident.get("assignTo", "Unassigned")
    state = incident.get("incidentState", "Unknown")
    
    # State emoji
    if state.lower() == "resolved":
        state_icon = "✅"
    elif state.lower() == "in progress":
        state_icon = "🔄"
    else:
        state_icon = "⚪"
    
    return f"**{inc_id}** — {description}\n  👤 {assignee} | {state_icon} {state}"


def format_incidents_list(incidents: List[Dict[str, Any]], show_scores: bool = False) -> str:
    """Format list of incidents for display."""
    if not incidents:
        return "📋 No incidents found."
    
    content = f"📋 **Past Incidents** ({len(incidents)} found)\n\n"
    
    for inc in incidents:
        if isinstance(inc, dict) and "incident" in inc:
            # It's a recommendation result with score
            content += format_incident(inc["incident"]) + "\n\n"
        else:
            # It's a plain incident
            content += format_incident(inc) + "\n\n"
    
    return content


if __name__ == "__main__":
    # Test the incident search
    test_queries = [
        "replication",
        "restart",
        "integrity check",
        "healthcheck"
    ]
    
    print("Testing incident search:\n")
    for query in test_queries:
        print(f"Query: {query}")
        recs = recommend_incidents(query, top_k=2, min_score=0.01)
        if recs:
            for rec in recs:
                print(f"  {rec['incident']['id']}: {rec['incident']['description'][:50]}... ({rec['score']:.0%})")
        else:
            print("  No matching incidents found")
        print()
