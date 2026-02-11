from typing import Any, Dict, List, TypedDict


class AgentState(TypedDict, total=False):
    contract_text: str
    contract_type: str
    focus_areas: List[str]
    contract_summary: str
    clause_examples: Dict[str, List[Dict[str, Any]]]
    violations: List[Dict[str, Any]]
    review_plan: List[Dict[str, Any]]
    role_reviews: List[Dict[str, Any]]
    final_summary: str
