from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from upgrade_rag.data import load_documents
from upgrade_rag.pipeline import UpgradeImpactRAG
from upgrade_rag.types import UserProfile


def main() -> None:
    docs = load_documents(str(ROOT / "data" / "kb_documents.jsonl"))
    rag = UpgradeImpactRAG(docs)

    profile = UserProfile(
        software="AsterixAPI",
        current_version="3.8",
        target_version="4.0",
        used_components=["auth", "routing", "background_jobs"],
        used_apis=["AuthMiddleware", "Router.include_router", "BackgroundTask"],
        frameworks=["StarLite", "Pydantic"],
        deployment=["kubernetes", "nginx"],
        risk_tolerance="low",
    )

    queries = [
        "What will actually break for our app if we upgrade now?",
        "Do we need code changes for auth and background jobs?",
        "Any incidents from real users after upgrading to 4.0?",
    ]

    out = []
    for q in queries:
        result = rag.answer(q, profile)
        out.append(
            {
                "query": q,
                "baseline_answer": result.baseline_answer,
                "enhanced_answer": result.enhanced_answer,
                "top_enhanced_docs": [
                    {
                        "id": x.doc.id,
                        "title": x.doc.title,
                        "score": round(x.score, 4),
                        "source_type": x.doc.source_type,
                        "breakdown": x.retrieval_breakdown,
                    }
                    for x in result.enhanced_docs[:5]
                ],
                "impact_summary": result.impact_summary[:5],
            }
        )

    output_path = ROOT / "artifacts" / "demo_output.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("Saved:", output_path)
    print("\n=== DEMO ANSWER (enhanced) ===\n")
    print(out[0]["enhanced_answer"])


if __name__ == "__main__":
    main()
