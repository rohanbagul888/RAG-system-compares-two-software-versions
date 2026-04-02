from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from upgrade_rag.data import load_documents
from upgrade_rag.pipeline import (
    UpgradeImpactRAG,
    generation_fix_coverage,
    generation_grounding_score,
    retrieval_precision_recall_at_k,
)
from upgrade_rag.types import UserProfile


def load_eval(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main() -> None:
    docs = load_documents(str(ROOT / "data" / "kb_documents.jsonl"))
    rag = UpgradeImpactRAG(docs)
    eval_rows = load_eval(ROOT / "data" / "eval_queries.jsonl")

    baseline_p, baseline_r = [], []
    enhanced_p, enhanced_r = [], []
    baseline_grounding, enhanced_grounding = [], []
    baseline_fixcov, enhanced_fixcov = [], []

    per_query = []

    for row in eval_rows:
        profile = UserProfile(**row["profile"])
        query = row["query"]
        gold_ids = row["gold_doc_ids"]
        expected_fix_keywords = row.get("expected_fix_keywords", [])

        result = rag.answer(query, profile)

        bp, br = retrieval_precision_recall_at_k(result.baseline_docs, gold_ids, k=5)
        ep, er = retrieval_precision_recall_at_k(result.enhanced_docs, gold_ids, k=5)

        bgs = generation_grounding_score(result.baseline_answer, result.baseline_docs)
        egs = generation_grounding_score(result.enhanced_answer, result.enhanced_docs)

        bfc = generation_fix_coverage(result.baseline_answer, expected_fix_keywords)
        efc = generation_fix_coverage(result.enhanced_answer, expected_fix_keywords)

        baseline_p.append(bp)
        baseline_r.append(br)
        enhanced_p.append(ep)
        enhanced_r.append(er)
        baseline_grounding.append(bgs)
        enhanced_grounding.append(egs)
        baseline_fixcov.append(bfc)
        enhanced_fixcov.append(efc)

        per_query.append(
            {
                "query": query,
                "baseline": {"precision@5": bp, "recall@5": br, "grounding": bgs, "fix_coverage": bfc},
                "enhanced": {"precision@5": ep, "recall@5": er, "grounding": egs, "fix_coverage": efc},
            }
        )

    summary = {
        "n_queries": len(eval_rows),
        "baseline": {
            "precision@5": statistics.mean(baseline_p) if baseline_p else 0.0,
            "recall@5": statistics.mean(baseline_r) if baseline_r else 0.0,
            "grounding": statistics.mean(baseline_grounding) if baseline_grounding else 0.0,
            "fix_coverage": statistics.mean(baseline_fixcov) if baseline_fixcov else 0.0,
        },
        "enhanced": {
            "precision@5": statistics.mean(enhanced_p) if enhanced_p else 0.0,
            "recall@5": statistics.mean(enhanced_r) if enhanced_r else 0.0,
            "grounding": statistics.mean(enhanced_grounding) if enhanced_grounding else 0.0,
            "fix_coverage": statistics.mean(enhanced_fixcov) if enhanced_fixcov else 0.0,
        },
        "per_query": per_query,
    }

    out_path = ROOT / "artifacts" / "evaluation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Saved:", out_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
