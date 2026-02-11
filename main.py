import argparse
import json
import logging
import os
from typing import Any, Dict, List, Optional, TypedDict

import dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from pinecone_indexing import PineconeDocumentIndexer


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


CLAUSE_INDEX_NAME = "legal-clauses"
LEGAL_DOCS_INDEX_NAME = "legal"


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


def _clean_env_value(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    value = value.strip()
    if value.startswith('"') and value.endswith('"'):
        value = value[1:-1]
    return value.strip()


def configure_env() -> None:
    dotenv.load_dotenv()

    openai_key = _clean_env_value(os.getenv("OPENAI_API_KEY"))
    if openai_key:
        os.environ["OPENAI_API_KEY"] = openai_key

    langsmith_key = _clean_env_value(os.getenv("LANGSMITH_API_KEY"))
    if langsmith_key:
        os.environ["LANGSMITH_API_KEY"] = langsmith_key
        os.environ.setdefault("LANGSMITH_TRACING", "true")
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
        os.environ.setdefault("LANGSMITH_PROJECT", "legal-assistant")


def get_llm() -> ChatOpenAI:
    return ChatOpenAI(model="gpt-4o-mini", temperature=0)


def _safe_json_loads(content: str) -> Any:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(content[start : end + 1])
        raise


def call_llm_json(llm: ChatOpenAI, system_prompt: str, user_prompt: str) -> Any:
    response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
    return _safe_json_loads(response.content)


def infer_context(state: AgentState) -> AgentState:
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


def retrieve_clause_examples(state: AgentState) -> AgentState:
    clause_indexer = PineconeDocumentIndexer(index_name=CLAUSE_INDEX_NAME)
    legal_docs_indexer = PineconeDocumentIndexer(index_name=LEGAL_DOCS_INDEX_NAME)

    contract_type = state.get("contract_type", "")
    focus_areas = state.get("focus_areas", [])
    contract_summary = state.get("contract_summary", "")

    query_parts = [contract_type, contract_summary] + focus_areas
    query = ". ".join([p for p in query_parts if p]) or "general contract clauses"

    general_filter = {
        "source": {"$eq": "clauses_json"},
        "contract_type": {"$eq": "General Clauses"},
    }
    specific_filter = {
        "source": {"$eq": "clauses_json"},
        "contract_type": {"$eq": contract_type},
    }

    general_matches = clause_indexer.search_documents(query, top_k=5, filter=general_filter)
    specific_matches = clause_indexer.search_documents(query, top_k=5, filter=specific_filter)
    semantic_matches = legal_docs_indexer.search_documents(
        query,
        top_k=3,
        filter={"source": {"$eq": "legal_docs"}},
    )

    def _format(matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        formatted: List[Dict[str, Any]] = []
        for match in matches:
            metadata = match.get("metadata", {})
            formatted.append({
                "clause_title": metadata.get("clause_title", metadata.get("clause_type", "Clause")),
                "clause_text": metadata.get("clause_text", ""),
                "contract_type": metadata.get("contract_type", ""),
                "semantic_score": match.get("score", 0.0),
            })
        return formatted

    def _format_semantic(matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        formatted: List[Dict[str, Any]] = []
        for match in matches:
            metadata = match.get("metadata", {})
            formatted.append({
                "clause_title": metadata.get("clause_type", "Semantic Match"),
                "clause_text": metadata.get("clause_text", ""),
                "contract_type": metadata.get("clause_type", ""),
                "semantic_score": match.get("score", 0.0),
            })
        return formatted

    return {
        "clause_examples": {
            "general": _format(general_matches),
            "specific": _format(specific_matches),
            "semantic_corpus": _format_semantic(semantic_matches),
        }
    }


def identify_violations(state: AgentState) -> AgentState:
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


def create_review_plan(state: AgentState) -> AgentState:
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


def run_review_plan(state: AgentState) -> AgentState:
    llm = get_llm()

    plan = state.get("review_plan", [])
    clause_examples = state.get("clause_examples", {})
    violations = state.get("violations", [])

    role_reviews: List[Dict[str, Any]] = []

    for step in plan:
        role = step.get("role", "Reviewer")
        focus = step.get("focus", "")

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


def summarize_ambiguity(state: AgentState) -> AgentState:
    llm = get_llm()

    system_prompt = (
        "You are a senior contract reviewer. Summarize clause violations and ambiguous phrases. "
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


def build_graph() -> Any:
    graph = StateGraph(AgentState)

    graph.add_node("infer_context", infer_context)
    graph.add_node("retrieve_clause_examples", retrieve_clause_examples)
    graph.add_node("identify_violations", identify_violations)
    graph.add_node("create_review_plan", create_review_plan)
    graph.add_node("run_review_plan", run_review_plan)
    graph.add_node("summarize_ambiguity", summarize_ambiguity)

    graph.set_entry_point("infer_context")
    graph.add_edge("infer_context", "retrieve_clause_examples")
    graph.add_edge("retrieve_clause_examples", "identify_violations")
    graph.add_edge("identify_violations", "create_review_plan")
    graph.add_edge("create_review_plan", "run_review_plan")
    graph.add_edge("run_review_plan", "summarize_ambiguity")
    graph.add_edge("summarize_ambiguity", END)

    return graph.compile()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clause violation review with LangGraph and Pinecone")
    parser.add_argument("--contract-file", help="Path to a contract text file")
    parser.add_argument("--contract-text", help="Contract text as a string")
    parser.add_argument("--contract-type", help="Optional contract type override")
    return parser.parse_args()


def main() -> None:
    configure_env()

    args = parse_args()
    if args.contract_file:
        with open(args.contract_file, "r", encoding="utf-8") as f:
            contract_text = f.read()
    elif args.contract_text:
        contract_text = args.contract_text
    else:
        logger.info("Reading contract text from stdin. Press Ctrl+D when done.")
        import sys
        contract_text = sys.stdin.read()

    initial_state: AgentState = {
        "contract_text": contract_text,
    }

    if args.contract_type:
        initial_state["contract_type"] = args.contract_type

    graph = build_graph()
    result = graph.invoke(initial_state)

    print("\n=== Final Ambiguity Summary ===\n")
    print(result.get("final_summary", "No summary generated."))


if __name__ == "__main__":
    main()
