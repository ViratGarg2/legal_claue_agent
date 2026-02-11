import json
from typing import Any, Dict, List

from llm_utils import call_llm_json, get_llm
from state import AgentState


def run_review_plan(state: AgentState) -> Dict[str, Any]:
    llm = get_llm()

    plan = state.get("review_plan", [])
    clause_examples = state.get("clause_examples", {})
    violations = state.get("violations", [])

    role_reviews: List[Dict[str, Any]] = []

    for step in plan:
        role = step.get("role", "Reviewer")
        focus = step.get("focus", "")
        if focus.lower() != "not applicable":
            

            system_prompt = (
            "You are acting as the specified legal reviewer. Validate the identified violations and surface "
            "ambiguous or risky phrases in the contract. Return strict JSON with key 'findings' as an array. "
            "Each finding must include: clause_title, ambiguous_phrases (array), reason (string), "
            "risk_level (low/medium/high), recommended_change."
        )

            user_prompt = (
            f"Role: {role}\n"
            f"Focus: {focus}\n"
            f"Contract type: {state.get('contract_type', '')}\n"
            f"Example clauses: {json.dumps(clause_examples, ensure_ascii=False)}\n"
            f"Violations: {json.dumps(violations, ensure_ascii=False)}\n"
            f"Contract text: {state.get('contract_text', '')}"
        )

            result = call_llm_json(llm, system_prompt, user_prompt)
            role_reviews.append({
            "role": role,
            "focus": focus,
            "findings": result.get("findings", []),
        })

    return {"role_reviews": role_reviews}
