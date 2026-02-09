"""
Colleague Search & Filtering Module
Handles filtering, searching, and displaying colleague information
"""

from typing import List, Dict, Any, Optional
from employees import list_employees


def get_unique_roles() -> List[str]:
    """Get list of all unique roles in colleague database"""
    colleagues = list_employees()
    roles = set()
    for colleague in colleagues:
        if colleague.get('role'):
            roles.add(colleague['role'].lower())
    return sorted(list(roles))


def get_unique_skills() -> List[str]:
    """Get list of all unique skills in colleague database"""
    colleagues = list_employees()
    skills = set()
    for colleague in colleagues:
        for skill in colleague.get('skills', []):
            skills.add(skill.lower())
    return sorted(list(skills))


def get_unique_projects() -> List[str]:
    """Get list of all unique projects in colleague database"""
    colleagues = list_employees()
    projects = set()
    for colleague in colleagues:
        for project in colleague.get('projects', []):
            projects.add(project.lower())
    return sorted(list(projects))


def get_on_call_colleagues() -> List[Dict[str, Any]]:
    """Get list of all colleagues currently on-call"""
    colleagues = list_employees()
    return [c for c in colleagues if c.get('on_call', False)]


def filter_by_on_call(colleagues: List[Dict[str, Any]], on_call_only: bool = True) -> List[Dict[str, Any]]:
    """Filter colleagues by on-call status"""
    if not on_call_only:
        return colleagues
    return [c for c in colleagues if c.get('on_call', False)]


def search_by_name(colleagues: List[Dict[str, Any]], query: str) -> List[Dict[str, Any]]:
    """Filter colleagues by name or bio text search"""
    if not query:
        return colleagues
    
    query_lower = query.lower()
    results = []
    
    for colleague in colleagues:
        name = colleague.get('name', '').lower()
        bio = colleague.get('bio', '').lower()
        role = colleague.get('role', '').lower()
        
        if (query_lower in name or 
            query_lower in bio or 
            query_lower in role):
            results.append(colleague)
    
    return results


def filter_by_role(colleagues: List[Dict[str, Any]], role_filter: str) -> List[Dict[str, Any]]:
    """Filter colleagues by role"""
    if not role_filter:
        return colleagues
    
    role_lower = role_filter.lower().strip()
    return [c for c in colleagues if c.get('role', '').lower() == role_lower]


def filter_by_skill(colleagues: List[Dict[str, Any]], skill_filter: str) -> List[Dict[str, Any]]:
    """Filter colleagues by skill (case-insensitive)"""
    if not skill_filter:
        return colleagues
    
    skill_lower = skill_filter.lower().strip()
    results = []
    
    for colleague in colleagues:
        skills = [s.lower() for s in colleague.get('skills', [])]
        if skill_lower in skills:
            results.append(colleague)
    
    return results


def filter_by_project(colleagues: List[Dict[str, Any]], project_filter: str) -> List[Dict[str, Any]]:
    """Filter colleagues by project (case-insensitive)"""
    if not project_filter:
        return colleagues
    
    project_lower = project_filter.lower().strip()
    results = []
    
    for colleague in colleagues:
        projects = [p.lower() for p in colleague.get('projects', [])]
        if project_lower in projects:
            results.append(colleague)
    
    return results


def apply_filters(
    colleagues: Optional[List[Dict[str, Any]]] = None,
    name_search: Optional[str] = None,
    role: Optional[str] = None,
    skill: Optional[str] = None,
    project: Optional[str] = None,
    on_call_only: bool = False
) -> List[Dict[str, Any]]:
    """
    Apply all filters sequentially to colleague list
    
    Args:
        colleagues: List of colleagues (if None, loads from database)
        name_search: Text search in name/bio/role
        role: Filter by role
        skill: Filter by skill
        project: Filter by project
        on_call_only: If True, only return on-call colleagues
    
    Returns:
        Filtered list of colleagues
    """
    if colleagues is None:
        colleagues = list_employees()
    
    # Apply filters in sequence
    results = colleagues
    
    if on_call_only:
        results = filter_by_on_call(results, True)
    
    if name_search:
        results = search_by_name(results, name_search)
    
    if role:
        results = filter_by_role(results, role)
    
    if skill:
        results = filter_by_skill(results, skill)
    
    if project:
        results = filter_by_project(results, project)
    
    return results


def format_colleague_card(colleague: Dict[str, Any]) -> str:
    """Format a single colleague's information as a card"""
    name = colleague.get('name', 'Unknown')
    role = colleague.get('role', 'N/A')
    contact = colleague.get('contact', 'N/A')
    skills = colleague.get('skills', [])
    projects = colleague.get('projects', [])
    bio = colleague.get('bio', '')
    on_call = colleague.get('on_call', False)
    
    # On-call indicator
    on_call_badge = "🔴 ON-CALL " if on_call else ""
    
    card = f"{on_call_badge}**{name}** — {role}\n"
    card += f"📧 {contact}\n"
    card += f"🎯 Skills: {', '.join(skills)}\n"
    
    if projects:
        card += f"📋 Projects: {', '.join(projects)}\n"
    
    if bio:
        card += f"📖 Bio: {bio}\n"
    
    return card


def format_colleagues_list(
    colleagues: List[Dict[str, Any]],
    show_count: bool = True
) -> str:
    """
    Format list of colleagues for display in chat
    
    Args:
        colleagues: List of colleague dictionaries
        show_count: Whether to show total/filtered count
    
    Returns:
        Formatted markdown string
    """
    if not colleagues:
        return "📭 No colleagues found matching your filters."
    
    content = "👥 **Colleagues**\n\n"
    
    if show_count:
        content += f"*Showing {len(colleagues)} colleague{'s' if len(colleagues) != 1 else ''}*\n\n"
    
    for i, colleague in enumerate(colleagues, 1):
        content += f"{i}. {format_colleague_card(colleague)}\n"
    
    return content


def get_filter_summary(
    total_count: int,
    filtered_count: int,
    filters_applied: Dict[str, str]
) -> str:
    """Generate a summary of applied filters"""
    summary = f"📊 Found {filtered_count} of {total_count} colleagues\n"
    
    if filters_applied:
        summary += "\n**Active Filters:**\n"
        for filter_type, value in filters_applied.items():
            if value:
                summary += f"• {filter_type}: {value}\n"
    
    return summary
