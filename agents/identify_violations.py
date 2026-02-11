import json
from typing import Any, Dict

from llm_utils import call_llm_json, get_llm
from state import AgentState


def identify_violations(state: AgentState) -> Dict[str, Any]:
    llm = get_llm()

    clause_examples = state.get("clause_examples", {})
    system_prompt = (
        "You are a legal compliance analyst. Identify which example clauses are violated by the contract. "
        "Do not critique the clause wording. Instead, locate exact or paraphrased phrases in the contract "
        "that conflict with the example clauses. Return strict JSON with key 'violations' as an array. "
        "Each item must include: clause_title, clause_text, contract_type, violating_phrases (array), "
        "violation_reason (string)."
    )

    user_prompt = (
        f"Contract text:\n{state.get('contract_text', '')}\n\n"
        f"Example clauses:\n{json.dumps(clause_examples, ensure_ascii=False)}"
    )

    result = call_llm_json(llm, system_prompt, user_prompt)
    return {"violations": result.get("violations", [])}
