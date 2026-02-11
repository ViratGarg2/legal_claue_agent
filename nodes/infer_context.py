from typing import Any, Dict

from llm_utils import call_llm_json, get_llm
from state import AgentState


def infer_context(state: AgentState) -> Dict[str, Any]:
    llm = get_llm()

    system_prompt = (
        "You are a legal contract assistant. Extract contract context from the input. "
        "Return strict JSON with keys: contract_type (string), focus_areas (array of strings), "
        "contract_summary (string)."
    )

    provided_contract_type = state.get("contract_type")
    user_prompt = (
        f"Contract text:\n{state['contract_text']}\n\n"
        f"If the user already provided a contract type, keep it. Provided type: {provided_contract_type}\n"
        "Infer focus areas based on the contract."
    )

    result = call_llm_json(llm, system_prompt, user_prompt)

    if provided_contract_type:
        result["contract_type"] = provided_contract_type

    return {
        "contract_type": result.get("contract_type", "Unknown"),
        "focus_areas": result.get("focus_areas", []),
        "contract_summary": result.get("contract_summary", ""),
    }
