from typing import Any, Dict, List

from config import CLAUSE_INDEX_NAME, LEGAL_DOCS_INDEX_NAME
from pinecone_indexing import PineconeDocumentIndexer
from state import AgentState


def retrieve_clause_examples(state: AgentState) -> Dict[str, Any]:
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
