"""
Chainlit Chat Interface for RAG Chatbot
Handles user queries, retrieval, generation, and display of results
"""

import chainlit as cl
from rag import RAGPipeline
from employees import add_employee, list_employees
from colleague_search import (
    apply_filters,
    get_unique_roles,
    get_unique_skills,
    get_unique_projects,
    get_on_call_colleagues,
    format_colleagues_list,
    get_filter_summary
)
from decision_tree import DecisionTreeWalker, should_trigger_decision_tree
from incidents import list_incidents, search_incidents, format_incidents_list
from links import list_links
import asyncio
from typing import Dict, Any


# Initialize RAG pipeline once at module load (shared across all users)
print("🔧 Initializing RAG pipeline...")
PIPELINE = RAGPipeline(
    llm_provider="openai",
    chunk_top_k=5,
    colleague_top_k=3
)
print("✓ Pipeline ready!\n")


@cl.on_chat_start
async def on_chat_start():
    """Initialize chat session"""
    
    # Initialize session state for decision tree
    cl.user_session.set("decision_tree_walker", None)
    
    # Welcome message
    msg = cl.Message(
        content="👋 Welcome to GTM-CHAT. Your GTM Documentation Assistant!\n\n"
                "I can help you find answers in our documentation about developing and administering GTM systems.\n\n"
                "**Quick Tips:**\n"
                "• Ask any question about GTM, databases, or infrastructure\n"
                "• I'll retrieve relevant documents and suggest expert colleagues\n"
                "• Type 'register' to join as an expert colleague\n"
                "• Type 'colleagues' to see who's registered\n"
                "• Type 'oncall' to see who's currently on-call\n"
                "• Type 'links' to see all useful links\n"
                "• Type 'incidents' to search/browse past incidents\n"
                "• Type 'failover' for incident response decision tree\n\n"
                "What would you like to know?",
        author="GTM-CHAT"
    )
    await msg.send()


@cl.on_message
async def on_message(message: cl.Message):
    """Handle incoming user messages"""
    
    user_input = message.content.strip()
    user_input_lower = user_input.lower()
    
    # Check if decision tree walkthrough is active
    walker = cl.user_session.get("decision_tree_walker")
    
    if walker and walker.is_active():
        # Handle cancel command
        if user_input_lower in ["cancel", "exit", "quit", "stop"]:
            cancel_msg = walker.cancel()
            cl.user_session.set("decision_tree_walker", None)
            await cl.Message(content=cancel_msg).send()
            return
        
        # Process answer in decision tree
        text, options, done = walker.answer(user_input)
        await cl.Message(content=text).send()
        
        if done:
            cl.user_session.set("decision_tree_walker", None)
        return
    
    # Check for special commands
    if user_input_lower == "register":
        await handle_register()
        return
    
    if user_input_lower == "colleagues":
        await handle_view_colleagues()
        return
    
    # Check for oncall command
    if user_input_lower == "oncall":
        await handle_view_oncall()
        return
    
    # Check for links command
    if user_input_lower == "links":
        await handle_view_links()
        return
    
    # Check for incidents command
    if user_input_lower == "incidents" or user_input_lower.startswith("incidents "):
        search_term = user_input[9:].strip() if user_input_lower.startswith("incidents ") else ""
        await handle_incidents(search_term)
        return
    
    # Check for failover/decision tree trigger
    if should_trigger_decision_tree(user_input_lower):
        await handle_decision_tree()
        return
    
    # Otherwise process as a normal query
    # Show "thinking" indicator
    thinking_msg = cl.Message(content="🔍 Searching documentation and retrieving results...")
    await thinking_msg.send()
    
    try:
        # Generate answer using RAG pipeline
        response = await asyncio.to_thread(
            PIPELINE.generate_answer,
            message.content
        )
        
        # Remove thinking message
        await thinking_msg.remove()
        
        # Display response
        await display_response(response)
        
    except Exception as e:
        await thinking_msg.remove()
        await cl.Message(content=f"❌ Error: {str(e)}").send()


async def handle_register():
    """Handle colleague registration via chat"""
    
    await cl.Message(content="## 📝 Register as a Colleague Expert\n\nLet's collect your information step by step.").send()
    
    # Collect form data
    res = await cl.AskUserMessage(content="**Step 1/7:** What's your full name?", timeout=300).send()
    name = res['output'].strip() if res else ""
    
    res = await cl.AskUserMessage(content="**Step 2/7:** What's your role? (e.g., Database Engineer, System Admin)", timeout=300).send()
    role = res['output'].strip() if res else ""
    
    res = await cl.AskUserMessage(content="**Step 3/7:** List your key skills (comma-separated)\nExample: PostgreSQL, backup, replication, UNIX", timeout=300).send()
    skills = [s.strip() for s in res['output'].split(',') if s.strip()] if res else []
    
    res = await cl.AskUserMessage(content="**Step 4/7:** Recent projects (comma-separated, or type 'skip')", timeout=300).send()
    projects_text = res['output'].strip() if res else ""
    projects = [] if projects_text.lower() == 'skip' else [p.strip() for p in projects_text.split(',') if p.strip()]
    
    res = await cl.AskUserMessage(content="**Step 5/7:** Brief bio about your experience (or type 'skip')", timeout=300).send()
    bio = "" if (not res or res['output'].strip().lower() == 'skip') else res['output'].strip()
    
    res = await cl.AskUserMessage(content="**Step 6/7:** Your contact email", timeout=300).send()
    contact = res['output'].strip() if res else ""
    
    res = await cl.AskUserMessage(content="**Step 7/7:** Are you currently on-call? 🔴 (yes/no)", timeout=300).send()
    on_call_text = res['output'].strip().lower() if res else "no"
    on_call = on_call_text in ['yes', 'y', 'true', '1']
    
    # Validate
    if not name or not role or not skills or not contact:
        await cl.Message(content="❌ Registration failed: Please fill in all required fields (Name, Role, Skills, Contact).").send()
        return
    
    if '@' not in contact:
        await cl.Message(content="❌ Registration failed: Please enter a valid email address.").send()
        return
    
    # Save
    try:
        add_employee(
            name=name,
            role=role,
            skills=skills,
            projects=projects,
            bio=bio,
            contact=contact,
            on_call=on_call
        )
        
        on_call_msg = "\n\n🔴 **You are marked as ON-CALL** and will be prioritized in recommendations!" if on_call else ""
        
        await cl.Message(
            content=f"✅ **Registration Successful!**\n\n"
                    f"Welcome, **{name}**! 🎉\n\n"
                    f"You'll now be recommended when colleagues ask about: *{', '.join(skills)}*{on_call_msg}"
        ).send()
    except Exception as e:
        await cl.Message(content=f"❌ Error: {str(e)}").send()


async def handle_view_colleagues():
    """Show list of registered colleagues with optional filtering"""
    
    colleagues = list_employees()
    total_count = len(colleagues)
    
    if not colleagues:
        await cl.Message(content="📭 No colleagues registered yet. Be the first! Type 'register' to get started.").send()
        return
    
    # Ask if user wants to filter
    res = await cl.AskUserMessage(
        content="Would you like to filter colleagues? (yes/no)",
        timeout=60
    ).send()
    
    apply_filters_flag = res['output'].strip().lower() in ['yes', 'y']
    filters = {}
    
    if apply_filters_flag:
        # Get available options
        available_roles = get_unique_roles()
        available_skills = get_unique_skills()
        available_projects = get_unique_projects()
        
        # Ask about filters
        await cl.Message(content="**Available filter options:**\n\n" +
                        f"Roles: {', '.join(available_roles)}\n" +
                        f"Skills: {', '.join(available_skills)}\n" +
                        f"Projects: {', '.join(available_projects)}").send()
        
        # Name search
        res = await cl.AskUserMessage(
            content="Search by name/bio? (type keyword or 'skip')",
            timeout=60
        ).send()
        if res and res['output'].lower() != 'skip':
            filters['name_search'] = res['output'].strip()
        
        # Role filter
        res = await cl.AskUserMessage(
            content="Filter by role? (type exact role or 'skip')",
            timeout=60
        ).send()
        if res and res['output'].lower() != 'skip':
            filters['role'] = res['output'].strip()
        
        # Skill filter
        res = await cl.AskUserMessage(
            content="Filter by skill? (type exact skill or 'skip')",
            timeout=60
        ).send()
        if res and res['output'].lower() != 'skip':
            filters['skill'] = res['output'].strip()
        
        # Project filter
        res = await cl.AskUserMessage(
            content="Filter by project? (type exact project or 'skip')",
            timeout=60
        ).send()
        if res and res['output'].lower() != 'skip':
            filters['project'] = res['output'].strip()
    
    # Apply filters
    filtered_colleagues = apply_filters(colleagues, **filters)
    
    # Display results
    content = format_colleagues_list(filtered_colleagues)
    await cl.Message(content=content).send()
    
    # Show filter summary if filters were applied
    if filters:
        summary = get_filter_summary(total_count, len(filtered_colleagues), filters)
        await cl.Message(content=summary).send()


async def handle_view_oncall():
    """Show all colleagues currently on-call"""
    
    on_call = get_on_call_colleagues()
    
    if not on_call:
        await cl.Message(content="🔴 No colleagues are currently marked as on-call.").send()
        return
    
    content = f"🔴 **On-Call Colleagues** ({len(on_call)} total)\n\n"
    
    for colleague in on_call:
        name = colleague.get('name', 'Unknown')
        role = colleague.get('role', '')
        contact = colleague.get('contact', '')
        skills = colleague.get('skills', [])
        
        content += f"**{name}** — {role}\n"
        content += f"  📧 {contact}\n"
        if skills:
            content += f"  🛠️ Skills: {', '.join(skills)}\n"
        content += "\n"
    
    await cl.Message(content=content).send()


async def handle_view_links():
    """Show all useful links"""
    
    links = list_links()
    
    if not links:
        await cl.Message(content="🔗 No useful links found in the database.").send()
        return
    
    content = f"🔗 **Useful Links** ({len(links)} total)\n\n"
    
    for link in links:
        name = link.get('name', 'Unknown')
        description = link.get('description', '')
        url = link.get('link', '')
        
        content += f"**{name}**\n"
        if description:
            content += f"  {description}\n"
        content += f"  [{url}]({url})\n\n"
    
    await cl.Message(content=content).send()


async def handle_incidents(search_term: str = ""):
    """Search and browse past incidents"""
    
    incidents = list_incidents()
    
    if not incidents:
        await cl.Message(content="📋 No incidents found in the database.").send()
        return
    
    # Filter by search term if provided
    if search_term:
        filtered = search_incidents(search_term)
        content = f"🔍 **Incidents matching '{search_term}'**\n\n"
        if filtered:
            for inc in filtered:
                state_icon = "✅" if inc.get("incidentState", "").lower() == "resolved" else "🔄"
                content += f"**{inc['id']}** — {inc['description']}\n"
                content += f"  👤 {inc.get('assignTo', 'Unassigned')} | {state_icon} {inc.get('incidentState', 'Unknown')}\n\n"
        else:
            content += "No matching incidents found.\n\n"
            content += "💡 *Tip: Try broader search terms, or just type 'incidents' to see all.*"
    else:
        # Show all incidents
        content = f"📋 **Past Incidents** ({len(incidents)} total)\n\n"
        for inc in incidents:
            state_icon = "✅" if inc.get("incidentState", "").lower() == "resolved" else "🔄"
            content += f"**{inc['id']}** — {inc['description']}\n"
            content += f"  👤 {inc.get('assignTo', 'Unassigned')} | {state_icon} {inc.get('incidentState', 'Unknown')}\n\n"
        
        content += "\n💡 *Tip: Type 'incidents <keyword>' to search (e.g., 'incidents replication')*"
    
    await cl.Message(content=content).send()


async def handle_decision_tree():
    """Start or continue incident response decision tree walkthrough"""
    
    walker = DecisionTreeWalker()
    cl.user_session.set("decision_tree_walker", walker)
    
    await cl.Message(
        content="🚨 **Incident Response Decision Tree**\n\n"
                "I'll guide you through the incident response process step by step.\n"
                "Type your answer (number or text) at each step.\n"
                "Type 'cancel' at any time to exit.\n\n"
                "---"
    ).send()
    
    # Start the walkthrough
    text, options, done = walker.start()
    await cl.Message(content=text).send()
    
    if done:
        cl.user_session.set("decision_tree_walker", None)


async def display_response(response: Dict[str, Any]):
    """Format and display the RAG response"""
    
    # Main answer
    await cl.Message(content=f"📚 **Answer**\n\n{response['answer']}").send()
    
    # Sources
    if response.get('sources'):
        content = format_sources(response['sources'])
        await cl.Message(content=content).send()
    
    # Useful Links
    if response.get('links'):
        content = format_links(response['links'])
        await cl.Message(content=content).send()
    
    # Related Incidents
    if response.get('incidents'):
        content = format_incidents(response['incidents'])
        await cl.Message(content=content).send()
    
    # Colleagues
    if response.get('colleagues'):
        content = format_colleagues(response['colleagues'])
        await cl.Message(content=content).send()


def format_sources(sources: list) -> str:
    """Format retrieved sources for display"""
    content = "📖 **Sources**\n\n"
    
    for source in sources:
        relevance = source.get('relevance_score', 0)
        semantic = source.get('semantic_score', 0)
        keyword = source.get('keyword_score', 0)
        
        # Visual indicator
        if relevance >= 0.75:
            indicator = "🟢"
        elif relevance >= 0.50:
            indicator = "🟡"
        else:
            indicator = "🔴"
        
        content += f"{indicator} **{source['doc_name']}** (Chunk {source['chunk_id']})\n"
        content += f"Relevance: {relevance:.2%} | Semantic: {semantic:.2%} | Keyword: {keyword:.2%}\n"
        content += f"> *{source['excerpt'][:200]}...*\n\n"
    
    return content


def format_links(links: list) -> str:
    """Format useful links for display"""
    if not links:
        return ""
    
    content = "🔗 **Useful Links**\n\n"
    
    for link in links:
        name = link.get('name', 'Unknown')
        description = link.get('description', '')
        url = link.get('url', '')
        
        content += f"**{name}**\n"
        if description:
            content += f"  {description}\n"
        content += f"  [{url}]({url})\n\n"
    
    return content


def format_incidents(incidents: list) -> str:
    """Format related incidents for display"""
    if not incidents:
        return ""
    
    content = "📋 **Related Past Incidents**\n\n"
    
    for inc in incidents:
        inc_id = inc.get('id', 'Unknown')
        description = inc.get('description', 'No description')
        assignee = inc.get('assignTo', 'Unassigned')
        state = inc.get('incidentState', 'Unknown')
        relevance = inc.get('relevance_score', 0)
        
        # State indicator
        state_icon = "✅" if state.lower() == "resolved" else "🔄"
        
        content += f"**{inc_id}** — {description}\n"
        content += f"  👤 {assignee} | {state_icon} {state} | Relevance: {relevance:.0%}\n\n"
    
    return content


def format_colleagues(colleagues: list) -> str:
    """Format colleague recommendations for display"""
    if not colleagues:
        return ""
    
    content = "👥 **Recommended Colleagues**\n\n"
    
    for colleague in colleagues:
        name = colleague.get('name', 'Unknown')
        role = colleague.get('role', '')
        contact = colleague.get('contact', '')
        skills = colleague.get('matched_skills', [])
        relevance = colleague.get('relevance_score', 0)
        on_call = colleague.get('on_call', False)
        
        # On-call badge
        on_call_badge = "🔴 ON-CALL " if on_call else ""
        
        content += f"{on_call_badge}**{name}** — {role}\n"
        content += f"  📧 {contact}\n"
        if skills:
            content += f"  🎯 Matched skills: {', '.join(skills)}\n"
        content += "\n"
    
    return content


if __name__ == "__main__":
    cl.run()