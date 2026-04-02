# Report: Upgrade Impact RAG

## 1. Objective

Build a Retrieval-Augmented Generation (RAG) system that answers upgrade questions in a practical way:

- Not just "what changed?"
- But "does this affect my app, and what should I fix first?"

Domain used here: software upgrade risk analysis for `AsterixAPI 3.8 -> 4.0` based on:

- release notes
- migration guides
- community breakage posts

## 2. Why This Domain Needs RAG

A base LLM often returns generic upgrade advice and cannot reliably cite version-specific, source-grounded breakages. This domain requires:

- **fresh or niche knowledge** from release artifacts and issue threads
- **evidence grounding** for high-stakes engineering changes
- **contextual relevance filtering** by the user's actual stack (APIs/components/frameworks)

So a retrieval-first system is necessary.

## 3. Data Sourcing

Knowledge base file: `data/kb_documents.jsonl`

Each record contains:

- source type (`release_notes`, `migration_guide`, `issue_post`, etc.)
- version path (`version_from`, `version_to`)
- impacted APIs/components/frameworks
- observed symptoms
- recommended fix actions

This schema allows both retrieval and impact-aware reasoning.

## 4. System Design

### 4.1 Baseline Pipeline

1. Query + software/version keywords
2. BM25 retrieval only
3. Restrict to release notes
4. Simple summary response

Limitations:

- misses community breakages and migration details
- no user-profile relevance filtering
- no impact severity or prioritization

### 4.2 Enhanced Pipeline

Implemented in `src/upgrade_rag/pipeline.py`.

1. **Query rewrite**: expand with terms like `breaking change`, `deprecated`, `removed`, plus profile/version terms.
2. **Hybrid retrieval**: BM25 + TF-IDF cosine score fusion.
3. **Reranking** with weighted features:
   - hybrid retrieval score
   - version compatibility (`version_from`, `version_to`)
   - source trust weight (migration guides/issues favored)
   - profile relevance overlap (components/APIs/frameworks)
4. **Impact classification**:
   - severity in `{critical, high, medium, low}`
   - reasons in "why you care"
   - fix actions from retrieved evidence
5. **Action-oriented generation**:
   - prioritize high-risk fixes first
   - include evidence list with URLs

### Advanced RAG Improvement Included

- Hybrid retrieval (keyword + vector)
- Reranking
- Query rewrite
- Profile-aware relevance filtering

## 5. Complete Implementation Coverage

The project includes:

- Preprocessing and indexing: `src/upgrade_rag/text_utils.py`
- Embedding-style retrieval (TF-IDF vectors) and BM25 retrieval
- Retrieval and reranking: `src/upgrade_rag/pipeline.py`
- Grounded generation with retrieved context
- Baseline + enhanced pipelines side-by-side
- Evaluation scripts and saved artifacts

## 6. Evaluation

Evaluation set: `data/eval_queries.jsonl` (5 queries, diverse intents)

Metrics:

- Retrieval: Precision@5, Recall@5
- Generation proxies: grounding overlap, fix-keyword coverage

Run command:

```bash
python scripts/evaluate.py
```

Observed results (`artifacts/evaluation.json`):

- Baseline Precision@5: **0.10**
- Enhanced Precision@5: **0.24**
- Baseline Recall@5: **0.30**
- Enhanced Recall@5: **1.00**
- Baseline Fix Coverage: **0.23**
- Enhanced Fix Coverage: **0.60**

Interpretation:

- Enhanced pipeline retrieves substantially more relevant upgrade evidence.
- Enhanced output is much better at including concrete fix actions.
- Grounding-overlap metric dropped because enhanced answers are longer and include planning language; this metric is a weak proxy and should be replaced by citation-level factuality checks.

## 7. Baseline vs Enhanced Summary

Baseline:

- generic and release-note-only
- low recall for concrete breakages

Enhanced:

- finds migration + incident evidence
- aligns to user stack
- classifies impact and gives prioritized fixes

## 8. Failure Modes

- Sparse or inconsistent metadata in source docs can hurt profile relevance.
- Version matching is string-based (no semantic range logic).
- Rule-based classifier can mis-rank nuanced risk.
- Fix extraction depends on existing `fixes` field quality.

## 9. Realistic Improvements

1. Add semantic version range reasoning.
2. Replace heuristic reranker with cross-encoder reranker.
3. Add contradiction handling across sources and confidence calibration.
4. Add citation-level answer verification and hallucination detector.
5. Incremental indexing pipeline for new releases/issues.

## 10. Reflection

The project demonstrates that upgrade-focused RAG should optimize for **actionable impact** rather than summary quality. In practical terms, retrieval quality and profile-aware filtering drive usefulness more than stylistic answer generation.
