from typing import Any, Dict

from llm_utils import call_llm_json, get_llm
from state import AgentState


def create_review_plan(state: AgentState) -> Dict[str, Any]:
    llm = get_llm()

    system_prompt = (
        "You are a legal workflow planner. Create a role-based review plan focused on clause violations. "
        "Return strict JSON with key 'plan' as an array of objects containing role and focus. "
        "Make sure to assign specialised roles depending on the type of violation (e.g., assign to a data privacy expert if there are GDPR-related violations). "
    )

    user_prompt = (
        f"Contract type: {state.get('contract_type', '')}\n"
        f"Focus areas: {state.get('focus_areas', [])}\n"
        f"Violations: {state.get('violations', [])}\n"
    )

    result = call_llm_json(llm, system_prompt, user_prompt)
    return {"review_plan": result.get("plan", [])}
