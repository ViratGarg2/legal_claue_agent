import argparse
import logging
import os
from typing import Optional

import dotenv
from langgraph.graph import END, StateGraph

from file_extractor import extract_text_from_file
from agents.create_review_plan import create_review_plan
from agents.identify_violations import identify_violations
from agents.infer_context import infer_context
from agents.retrieve_clause_examples import retrieve_clause_examples
from agents.run_review_plan import run_review_plan
from agents.summarize_ambiguity import summarize_ambiguity
from state import AgentState


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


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


def build_graph() -> StateGraph:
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
        contract_text = extract_text_from_file(args.contract_file)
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
