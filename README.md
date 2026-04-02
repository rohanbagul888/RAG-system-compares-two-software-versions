# Upgrade Impact RAG

A Retrieval-Augmented Generation (RAG) system that compares two software versions and answers:

- Do these breaking changes affect my specific usage?
- What should I fix before/after upgrade?

The system retrieves evidence from release notes, migration guides, and community breakage posts, then filters by user profile and classifies impact.

## Key Features

- Baseline pipeline: simple keyword retrieval + generic answer.
- Enhanced pipeline:
  - Hybrid retrieval (BM25 + TF-IDF cosine)
  - Query rewrite for upgrade/breaking intent
  - Rule-based reranking favoring migration guides and concrete breakage evidence
  - Profile-aware filtering by frameworks/APIs/components in use
  - Impact classification (`critical`, `high`, `medium`, `low`) and fix recommendations

## Project Structure

- `src/upgrade_rag/` : core pipeline code
- `data/kb_documents.jsonl` : source knowledge base
- `data/eval_queries.jsonl` : evaluation set with gold evidence ids
- `scripts/run_demo.py` : demo runner
- `scripts/evaluate.py` : retrieval + generation evaluation
- `report.md` : design decisions, results, reflection
- `demo_log.md` : sample inputs and outputs

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_demo.py
python scripts/evaluate.py
```

## Customize For Your Domain

1. Replace `data/kb_documents.jsonl` with your real corpus.
2. Keep fields similar (`source_type`, `text`, `apis`, `frameworks`, `fixes`, etc.) for best results.
3. Add domain-specific query rewrite terms in `src/upgrade_rag/pipeline.py`.

## Notes

- The generator is deterministic/rule-based to keep the project runnable without external API keys.
- You can swap generation with your preferred LLM by replacing `generate_answer` in `src/upgrade_rag/pipeline.py`.
