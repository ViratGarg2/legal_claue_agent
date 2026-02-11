from typing import Any, Dict

from llm_utils import call_llm_json, get_llm
from state import AgentState


def create_review_plan(state: AgentState) -> Dict[str, Any]:
    llm = get_llm()

    system_prompt = (
        "You are a legal workflow planner. Create a role-based review plan focused on clause violations. "
        "Return strict JSON with key 'plan' as an array of objects containing role and focus. "
        "Ensure roles include Employment Law Specialist, Compliance Officer, "
        "Intellectual Property Counsel, and Financial Terms Analyst (mark focus as 'not applicable' if needed)."
    )

    user_prompt = (
        f"Contract type: {state.get('contract_type', '')}\n"
        f"Focus areas: {state.get('focus_areas', [])}\n"
        f"Summary: {state.get('contract_summary', '')}"
    )

    result = call_llm_json(llm, system_prompt, user_prompt)
    return {"review_plan": result.get("plan", [])}
