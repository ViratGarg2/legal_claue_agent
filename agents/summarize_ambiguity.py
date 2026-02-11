import json
from typing import Any, Dict

from langchain_core.messages import HumanMessage, SystemMessage

from llm_utils import get_llm
from state import AgentState


def summarize_ambiguity(state: AgentState) -> Dict[str, Any]:
    llm = get_llm()

    system_prompt = (
        "show that document has no ambigous terms or violations if violations and role reviews are empty and don't give any further informations.. "
        "Else if violations or role reviews are present, You are a senior contract reviewer. Summarize clause violations and ambiguous phrases. "
        "Reference clause titles, quote or paraphrase the violating phrases, and explain why they are ambiguous. "
        "Provide a concise but detailed final summary."
        
    )

    user_prompt = (
        f"Contract type: {state.get('contract_type', '')}\n"
        f"Example clauses: {json.dumps(state.get('clause_examples', {}), ensure_ascii=False)}\n"
        f"Violations: {json.dumps(state.get('violations', []), ensure_ascii=False)}\n"
        f"Role reviews: {json.dumps(state.get('role_reviews', []), ensure_ascii=False)}"
    )

    response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])

    return {"final_summary": response.content}
