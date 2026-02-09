"""
Colleague recommendation and employee management.
- TF-IDF semantic matching for colleague recommendations.
- CRUD operations for adding/updating employees (designed for UI integration).
- Embedding-based similarity (used by embeddings.py).
"""

import json
from typing import List, Dict, Any, Optional
from pathlib import Path
import numpy as np
from datetime import datetime

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    raise ImportError("sklearn is required. Install with: pip install scikit-learn")


EMPLOYEE_PATH = Path(__file__).parent / "employees.json"


def load_employees() -> List[Dict[str, Any]]:
    """Load employee records from JSON."""
    with EMPLOYEE_PATH.open('r', encoding='utf-8') as f:
        return json.load(f)


def _employee_to_text(emp: Dict[str, Any]) -> str:
    """Convert employee record to searchable text."""
    parts = [
        emp.get("role", ""),
        " ".join(emp.get("skills", [])),
        " ".join(emp.get("projects", [])),
        emp.get("bio", ""),
    ]
    return " . ".join([p for p in parts if p.strip()])


def build_tfidf_index(employees: List[Dict[str, Any]]):
    """Build TF-IDF vectorizer and matrix from employee corpus."""
    texts = [_employee_to_text(e) for e in employees]
    vectorizer = TfidfVectorizer(
        stop_words='english',
        max_features=5000,
        ngram_range=(1, 2),
        min_df=1
    )
    X = vectorizer.fit_transform(texts)
    return vectorizer, X


def recommend_colleagues(
    query: str,
    top_k: int = 3,
    employees: Optional[List[Dict[str, Any]]] = None,
    min_score: float = 0.0
) -> List[Dict[str, Any]]:
    """
    Recommend colleagues based on query relevance (TF-IDF + cosine similarity).
    
    Args:
        query: User question or topic.
        top_k: Number of recommendations to return.
        employees: Optional list of employee dicts (uses file if None).
        min_score: Minimum relevance score to include (0–1).
    
    Returns:
        List of dicts: {"employee": {...}, "score": float, "matched_skills": [...]}
    """
    if employees is None:
        employees = load_employees()
    
    if not employees:
        return []
    
    vectorizer, X = build_tfidf_index(employees)
    
    # vectorize query
    q_vec = vectorizer.transform([query])
    scores = cosine_similarity(q_vec, X).ravel()
    
    # sort and filter
    indices = np.argsort(-scores)
    results = []
    
    for idx in indices:
        if len(results) >= top_k:
            break
        
        score = float(scores[idx])
        if score < min_score:
            continue
        
        emp = employees[idx]
        
        # extract matched skills (simple greedy match)
        query_lower = query.lower()
        matched_skills = [
            s for s in emp.get("skills", [])
            if any(word in query_lower for word in s.split())
        ]
        
        results.append({
            "employee": emp,
            "score": score,
            "matched_skills": matched_skills,
            "on_call": emp.get("on_call", False)
        })
    
    # Sort by: on-call with skills > on-call without skills > not on-call with skills
    # Strategy 2: Prioritize on-call + skill match
    def sort_key(rec):
        has_skills = len(rec['matched_skills']) > 0
        is_on_call = rec['on_call']
        # Higher priority = higher number
        if is_on_call and has_skills:
            return (3, rec['score'])  # Best: on-call + skills
        elif has_skills:
            return (2, rec['score'])  # Good: skills match
        elif is_on_call:
            return (1, rec['score'])  # Ok: on-call but no skill match
        else:
            return (0, rec['score'])  # Lowest
    
    results.sort(key=sort_key, reverse=True)
    
    return results


def format_recommendation(rec: Dict[str, Any]) -> str:
    """Pretty-print a single recommendation."""
    emp = rec["employee"]
    score = rec["score"]
    skills = rec.get("matched_skills", [])
    
    skill_text = f" (matched skills: {', '.join(skills)})" if skills else ""
    
    return (
        f"  • {emp['name']} ({emp['role']}) — relevance: {score:.2%}{skill_text}\n"
        f"    📧 {emp['contact']}"
    )


def add_employee(
    name: str,
    role: str,
    skills: List[str],
    projects: List[str],
    bio: str = "",
    contact: str = "",
    on_call: bool = False
) -> Dict[str, Any]:
    """
    Add a new employee to the database.
    
    Args:
        name: Full name.
        role: Job title.
        skills: List of skill tags.
        projects: List of project names/descriptions.
        bio: Short biography.
        contact: Email or contact info.
        on_call: Whether the employee is currently on-call.
    
    Returns:
        The created employee dict with new ID.
    """
    employees = load_employees()
    
    # Generate new ID
    max_id = max((e.get("id", 0) for e in employees), default=0)
    new_id = max_id + 1
    
    new_emp = {
        "id": new_id,
        "name": name,
        "role": role,
        "skills": [s.lower().strip() for s in skills],
        "projects": [p.strip() for p in projects],
        "bio": bio.strip(),
        "contact": contact.strip(),
        "on_call": on_call,
        "added_at": datetime.now().isoformat()
    }
    
    employees.append(new_emp)
    
    # Save back to JSON
    with EMPLOYEE_PATH.open('w', encoding='utf-8') as f:
        json.dump(employees, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Added employee: {name} (ID: {new_id})")
    return new_emp


def update_employee(emp_id: int, **updates) -> Optional[Dict[str, Any]]:
    """
    Update an existing employee's fields.
    
    Args:
        emp_id: Employee ID.
        **updates: Fields to update (e.g., skills=[...], projects=[...]).
    
    Returns:
        Updated employee dict, or None if not found.
    """
    employees = load_employees()
    
    for emp in employees:
        if emp["id"] == emp_id:
            for key, value in updates.items():
                if key in ["skills", "projects"]:
                    # Normalize list fields
                    emp[key] = [v.lower().strip() if isinstance(v, str) else v for v in value]
                elif isinstance(value, str):
                    emp[key] = value.strip()
                else:
                    emp[key] = value
            
            emp["updated_at"] = datetime.now().isoformat()
            
            # Save back
            with EMPLOYEE_PATH.open('w', encoding='utf-8') as f:
                json.dump(employees, f, indent=2, ensure_ascii=False)
            
            print(f"✓ Updated employee ID {emp_id}")
            return emp
    
    print(f"✗ Employee ID {emp_id} not found")
    return None


def delete_employee(emp_id: int) -> bool:
    """
    Delete an employee by ID.
    
    Args:
        emp_id: Employee ID.
    
    Returns:
        True if deleted, False if not found.
    """
    employees = load_employees()
    original_len = len(employees)
    employees = [e for e in employees if e["id"] != emp_id]
    
    if len(employees) < original_len:
        with EMPLOYEE_PATH.open('w', encoding='utf-8') as f:
            json.dump(employees, f, indent=2, ensure_ascii=False)
        print(f"✓ Deleted employee ID {emp_id}")
        return True
    
    print(f"✗ Employee ID {emp_id} not found")
    return False


def get_employee(emp_id: int) -> Optional[Dict[str, Any]]:
    """Get a single employee by ID."""
    employees = load_employees()
    for emp in employees:
        if emp["id"] == emp_id:
            return emp
    return None


def list_employees() -> List[Dict[str, Any]]:
    """List all employees."""
    return load_employees()


if __name__ == "__main__":
    # demo
    query = "help with postgresql replication and backup procedures"
    recs = recommend_colleagues(query, top_k=3, min_score=0.1)
    
    if recs:
        print(f"\n🔍 Query: {query}\n")
        print("🧑‍� Recommended colleagues:\n")
        for rec in recs:
            print(format_recommendation(rec))
    else:
        print("No matches found.")
