# Legal Assistant – Clause Violation & Ambiguity Reviewer

This project builds a **LangGraph‑orchestrated legal assistant** that:
- Retrieves the most relevant **general** and **contract‑specific** clauses from a curated library.
- Retrieves **semantic matches** from a clause corpus indexed in Pinecone.
- Identifies **violations** in a provided contract (which clauses are being violated and by which phrases).
- Produces a **role‑based legal review** (Employment, Compliance, IP, Financial).
- Summarizes **ambiguous phrases** and explains why they are ambiguous.

The workflow is deterministic and traceable, using **GPT‑4o‑mini** and **LangSmith** for active monitoring.

---

## Key Features
- **Hybrid Retrieval**
  - Top‑5 general clauses from `clauses.json` (Pinecone index: `legal-clauses`).
  - Top‑5 specific clauses from `clauses.json` for the inferred contract type.
  - Top‑3 semantic matches from `legal_docs.csv` (Pinecone index: `legal`).

- **Clause Violation Detection**
  - Finds clauses that the contract violates.
  - Extracts the **exact phrases** or paraphrases responsible for violations.

- **Role‑Based Review Plan**
  - Employment Law Specialist
  - Compliance Officer
  - Intellectual Property Counsel
  - Financial Terms Analyst

- **Ambiguity Summary**
  - Consolidates violations and ambiguous phrases into a single detailed report.

---

## Project Layout
```
legal_assistant/
├── main.py                      # LangGraph workflow
├── pinecone_indexing.py         # Indexing scripts for Pinecone
├── clauses.json                 # Curated clause library
├── legal_docs.csv               # Clause corpus for semantic retrieval
├── .env                         # API keys
├── pyproject.toml
└── README.md
```

---

## API Keys Required
Create a `.env` file in the project root with the following keys:
```
OPENAI_API_KEY=your_openai_key
PINECONE_API_KEY=your_pinecone_key
LANGSMITH_API_KEY=your_langsmith_key
```

Optional (if you want to override defaults):
```
LANGSMITH_PROJECT=legal-assistant
LANGSMITH_TRACING=true
LANGCHAIN_TRACING_V2=true
```

---

## Install Dependencies (uv)
From the project directory:
```
uv venv
source .venv/bin/activate
uv sync
```

If you prefer to install the Pinecone-specific requirements file:
```
uv pip install -r requirements_pinecone.txt
```

---

## Index Data in Pinecone
You must index data before running the agent workflow.

### Index legal_docs.csv (semantic corpus)
```
uv run python pinecone_indexing.py --index-legal-docs
```

### Index clauses.json (curated library)
```
uv run python pinecone_indexing.py --index-clauses
```

### Index both at once
```
uv run python pinecone_indexing.py --index-legal-docs --index-clauses
```

---

## Run the Agent Workflow
### From a contract file
```
uv run python main.py --contract-file /path/to/contract.txt
```

### From inline text
```
uv run python main.py --contract-text "<paste contract here>"
```

### With a contract type override
```
uv run python main.py --contract-file /path/to/contract.txt --contract-type "Employment Contract"
```

The output is a **final ambiguity summary** with:
- Clauses violated
- Violating phrases
- Ambiguous terms
- Reasoning and recommendations

---

## Active Monitoring with LangSmith
The workflow is traced automatically when `LANGSMITH_API_KEY` is present.

### Steps
1. Ensure `.env` contains your `LANGSMITH_API_KEY`.
2. Run the workflow as usual.
3. Open the LangSmith dashboard:
   - https://smith.langchain.com
4. Select project `legal-assistant` to view:
   - Full traces of each LangGraph node
   - Inputs/outputs of every LLM call
   - Latency, errors, and metadata

If you do not see traces:
- Verify `LANGSMITH_TRACING=true` and `LANGCHAIN_TRACING_V2=true` are set.
- Restart your shell/session after updating `.env`.

---

## Notes
- The assistant uses `gpt-4o-mini` with `temperature=0` for deterministic outputs.
- Pinecone indexes:
  - `legal-clauses` for `clauses.json`
  - `legal` for `legal_docs.csv`

---

## Quick Start
```
uv run python pinecone_indexing.py --index-legal-docs --index-clauses
uv run python main.py --contract-file /path/to/contract.txt
```
