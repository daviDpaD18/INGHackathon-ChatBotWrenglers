"""
Decision Tree Interactive Walkthrough Module
Guides users through incident response decision tree step-by-step.
"""

import json
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path


DECISION_TREE_PATH = Path(__file__).parent / "Decision_tree.json"


def load_decision_tree() -> Dict[str, Any]:
    """Load decision tree from JSON file."""
    if not DECISION_TREE_PATH.exists():
        return {}
    
    with DECISION_TREE_PATH.open('r', encoding='utf-8') as f:
        return json.load(f)


def get_node_text(node: Dict[str, Any]) -> str:
    """Get the text/question from a node."""
    return node.get("text", "")


def get_branches(node: Dict[str, Any]) -> Dict[str, Any]:
    """Get available branches from a node."""
    return node.get("branches", {})


def has_branches(node: Dict[str, Any]) -> bool:
    """Check if node has decision branches."""
    return bool(node.get("branches"))


def has_next(node: Dict[str, Any]) -> bool:
    """Check if node has a 'next' continuation."""
    return "next" in node and node["next"] is not None


def get_next_node(node: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Get the 'next' node if exists."""
    return node.get("next")


def is_leaf_node(node: Dict[str, Any]) -> bool:
    """Check if this is a terminal/leaf node (no more decisions)."""
    return not has_branches(node) and not has_next(node)


def format_question(text: str, options: List[str]) -> str:
    """Format a question with numbered options."""
    content = f"❓ **{text}**\n\n"
    content += "Please choose an option:\n"
    for i, option in enumerate(options, 1):
        content += f"  **{i}.** {option}\n"
    content += "\n*Type the number or the option text*"
    return content


def format_action(text: str) -> str:
    """Format an action/result node."""
    return f"✅ **Action:** {text}"


def format_info(text: str) -> str:
    """Format an informational node."""
    return f"ℹ️ {text}"


class DecisionTreeWalker:
    """
    Handles navigation through the decision tree.
    Maintains state for an interactive session.
    """
    
    def __init__(self):
        self.tree = load_decision_tree()
        self.current_node = None
        self.path = []  # Track the path taken
        self.active = False
    
    def start(self) -> Tuple[str, List[str]]:
        """
        Start the decision tree walkthrough.
        Returns: (question_text, list_of_options) or (action_text, empty_list)
        """
        self.current_node = self.tree.get("start", {})
        self.path = []
        self.active = True
        
        return self._get_current_state()
    
    def answer(self, user_input: str) -> Tuple[str, List[str], bool]:
        """
        Process user's answer and advance the tree.
        
        Args:
            user_input: User's response (number or text)
        
        Returns:
            (response_text, options, is_complete)
        """
        if not self.active or not self.current_node:
            return ("Decision tree not active. Type 'incident' to start.", [], True)
        
        branches = get_branches(self.current_node)
        
        # If current node is an INFO node (has 'next' but no 'branches')
        # User just needs to acknowledge to continue
        if not branches and has_next(self.current_node):
            # Record info and advance
            self.path.append((get_node_text(self.current_node), "→"))
            self.current_node = get_next_node(self.current_node)
            return self._get_current_state()
        
        if branches:
            # Find matching branch
            options = list(branches.keys())
            selected_branch = None
            
            # Try to match by number
            try:
                idx = int(user_input.strip()) - 1
                if 0 <= idx < len(options):
                    selected_branch = options[idx]
            except ValueError:
                pass
            
            # Try to match by text (case-insensitive, partial match)
            if not selected_branch:
                user_lower = user_input.strip().lower()
                for option in options:
                    if user_lower == option.lower() or user_lower in option.lower():
                        selected_branch = option
                        break
            
            if not selected_branch:
                # Invalid input - repeat question
                text = get_node_text(self.current_node)
                return (
                    f"⚠️ Invalid option. Please choose from the list.\n\n{format_question(text, options)}",
                    options,
                    False
                )
            
            # Record the choice
            self.path.append((get_node_text(self.current_node), selected_branch))
            
            # Move to selected branch
            self.current_node = branches[selected_branch]
            
        elif has_next(self.current_node):
            # Auto-advance through 'next' nodes
            self.path.append((get_node_text(self.current_node), "→"))
            self.current_node = get_next_node(self.current_node)
        
        return self._get_current_state()
    
    def _get_current_state(self) -> Tuple[str, List[str], bool]:
        """
        Get current state: question/action, options, and completion status.
        """
        if not self.current_node:
            return ("Error: No current node", [], True)
        
        text = get_node_text(self.current_node)
        
        # Check if this is a question node (has branches)
        if has_branches(self.current_node):
            options = list(get_branches(self.current_node).keys())
            return (format_question(text, options), options, False)
        
        # Check if there's a 'next' continuation (INFO node)
        if has_next(self.current_node):
            # Show info text and ask user to continue
            return (f"ℹ️ **{text}**\n\n*Type 'ok' or press Enter to continue...*", [], False)
        
        # Leaf node - end of tree
        self.active = False
        summary = self._format_summary()
        return (f"{format_action(text)}\n\n{summary}", [], True)
    
    def _format_summary(self) -> str:
        """Format the path taken through the tree."""
        if not self.path:
            return ""
        
        content = "---\n📋 **Decision Path Summary:**\n"
        for i, (question, answer) in enumerate(self.path, 1):
            if answer != "→":
                content += f"  {i}. {question} → **{answer}**\n"
        
        return content
    
    def cancel(self) -> str:
        """Cancel the current walkthrough."""
        self.active = False
        self.current_node = None
        self.path = []
        return "🛑 Decision tree walkthrough cancelled."
    
    def is_active(self) -> bool:
        """Check if walkthrough is in progress."""
        return self.active


# Trigger keywords for failover decision tree
FAILOVER_TRIGGERS = [
    "failover", 
    "decision tree",
    "dr procedure"
]


def should_trigger_decision_tree(query: str) -> bool:
    """Check if query should trigger the decision tree (failover only)."""
    query_lower = query.lower().strip()
    
    # Exact command
    if query_lower in ["decision tree", "failover"]:
        return True
    
    # Partial match
    for trigger in FAILOVER_TRIGGERS:
        if trigger in query_lower:
            return True
    
    return False


if __name__ == "__main__":
    # Test the decision tree walker
    walker = DecisionTreeWalker()
    
    print("Starting decision tree walkthrough...\n")
    text, options, done = walker.start()
    print(text)
    print()
    
    # Simulate a walkthrough
    test_answers = ["yes", "yes", "5", "yes", "yes", "yes", "no"]
    
    for answer in test_answers:
        if done:
            break
        print(f"User: {answer}")
        text, options, done = walker.answer(answer)
        print(text)
        print()
