from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Tuple

from .text_utils import BM25Index, TfIdfIndex, minmax_normalize, tokenize
from .types import Document, PipelineResult, RetrievedDoc, UserProfile


class UpgradeImpactRAG:
    def __init__(self, docs: List[Document]) -> None:
        self.docs = docs
        self.doc_texts = [self._compose_doc_text(d) for d in docs]
        self.bm25 = BM25Index(self.doc_texts)
        self.tfidf = TfIdfIndex(self.doc_texts)

    def _compose_doc_text(self, d: Document) -> str:
        fields = [
            d.title,
            d.text,
            " ".join(d.components),
            " ".join(d.apis),
            " ".join(d.frameworks),
            " ".join(d.symptoms),
            " ".join(d.tags),
        ]
        return "\n".join(fields)

    def _rewrite_query(self, query: str, profile: UserProfile) -> str:
        intent_terms = [
            "breaking change",
            "migration",
            "deprecated",
            "removed",
            "runtime error",
            "upgrade failure",
            "backward incompatible",
        ]
        profile_terms = profile.used_components + profile.used_apis + profile.frameworks + profile.deployment
        version_terms = [profile.software, profile.current_version, profile.target_version]
        joined = " ".join(intent_terms + profile_terms + version_terms)
        return f"{query} {joined}".strip()

    def _version_match(self, d: Document, profile: UserProfile) -> float:
        exact = d.version_from == profile.current_version and d.version_to == profile.target_version
        if exact:
            return 1.0
        to_match = d.version_to == profile.target_version
        from_match = d.version_from == profile.current_version
        if to_match and from_match:
            return 0.85
        if to_match:
            return 0.6
        if from_match:
            return 0.4
        return 0.15

    def _profile_relevance(self, d: Document, profile: UserProfile) -> float:
        boosts = 0.0
        hits = 0

        def overlap(a: List[str], b: List[str]) -> int:
            return len(set(x.lower() for x in a) & set(x.lower() for x in b))

        comp_hits = overlap(d.components, profile.used_components)
        api_hits = overlap(d.apis, profile.used_apis)
        fw_hits = overlap(d.frameworks, profile.frameworks)

        if comp_hits:
            boosts += min(0.35, 0.12 * comp_hits)
            hits += comp_hits
        if api_hits:
            boosts += min(0.4, 0.15 * api_hits)
            hits += api_hits
        if fw_hits:
            boosts += min(0.25, 0.12 * fw_hits)
            hits += fw_hits

        if hits == 0:
            return 0.05
        return min(1.0, 0.2 + boosts)

    def _source_weight(self, source_type: str) -> float:
        weights = {
            "migration_guide": 1.0,
            "release_notes": 0.85,
            "issue_post": 0.9,
            "forum_post": 0.75,
            "blog": 0.65,
        }
        return weights.get(source_type, 0.6)

    def retrieve_baseline(self, query: str, profile: UserProfile, k: int = 5) -> List[RetrievedDoc]:
        query = query + f" {profile.software} {profile.current_version} {profile.target_version}"
        bm25_scores = self.bm25.score(query)
        ranked = sorted(range(len(self.docs)), key=lambda i: bm25_scores[i], reverse=True)

        out: List[RetrievedDoc] = []
        for idx in ranked:
            d = self.docs[idx]
            if d.source_type != "release_notes":
                continue
            out.append(
                RetrievedDoc(
                    doc=d,
                    score=bm25_scores[idx],
                    retrieval_breakdown={"bm25": bm25_scores[idx]},
                )
            )
            if len(out) >= k:
                break
        return out

    def retrieve_enhanced(self, query: str, profile: UserProfile, k: int = 8) -> List[RetrievedDoc]:
        rewritten = self._rewrite_query(query, profile)
        bm25_raw = self.bm25.score(rewritten)
        vec_raw = self.tfidf.score(rewritten)
        bm25_scores = minmax_normalize(bm25_raw)
        vec_scores = minmax_normalize(vec_raw)

        results: List[RetrievedDoc] = []
        for i, d in enumerate(self.docs):
            hybrid = 0.55 * bm25_scores[i] + 0.45 * vec_scores[i]
            version = self._version_match(d, profile)
            source = self._source_weight(d.source_type)
            relevance = self._profile_relevance(d, profile)

            rerank = 0.55 * hybrid + 0.2 * version + 0.15 * source + 0.1 * relevance
            results.append(
                RetrievedDoc(
                    doc=d,
                    score=rerank,
                    retrieval_breakdown={
                        "hybrid": round(hybrid, 4),
                        "version": round(version, 4),
                        "source": round(source, 4),
                        "profile": round(relevance, 4),
                    },
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:k]

    def classify_impact(self, retrieved: List[RetrievedDoc], profile: UserProfile) -> List[Dict[str, Any]]:
        impacts: List[Dict[str, Any]] = []

        for r in retrieved:
            d = r.doc
            relevance = self._profile_relevance(d, profile)
            symptom_text = " ".join(d.symptoms).lower()
            text = d.text.lower()
            severity_points = 0

            if any(k in text for k in ["removed", "no longer", "incompatible", "default changed"]):
                severity_points += 2
            if any(k in symptom_text for k in ["crash", "500", "panic", "fails to start", "data loss"]):
                severity_points += 2
            if relevance > 0.45:
                severity_points += 2
            if d.source_type == "migration_guide":
                severity_points += 1

            if severity_points >= 6:
                severity = "critical"
            elif severity_points >= 4:
                severity = "high"
            elif severity_points >= 2:
                severity = "medium"
            else:
                severity = "low"

            impacts.append(
                {
                    "doc_id": d.id,
                    "title": d.title,
                    "severity": severity,
                    "why_you_care": self._why_you_care(d, profile, relevance),
                    "fixes": d.fixes,
                    "url": d.url,
                }
            )

        impacts.sort(key=lambda x: ["low", "medium", "high", "critical"].index(x["severity"]))
        impacts.reverse()
        return impacts

    def _why_you_care(self, d: Document, profile: UserProfile, relevance: float) -> str:
        overlaps = []
        lower_profile_apis = {x.lower() for x in profile.used_apis}
        lower_profile_components = {x.lower() for x in profile.used_components}
        lower_profile_fw = {x.lower() for x in profile.frameworks}

        overlaps += [a for a in d.apis if a.lower() in lower_profile_apis]
        overlaps += [c for c in d.components if c.lower() in lower_profile_components]
        overlaps += [f for f in d.frameworks if f.lower() in lower_profile_fw]

        if overlaps:
            joined = ", ".join(sorted(set(overlaps))[:4])
            return f"Direct overlap with your stack: {joined}. Relevance={relevance:.2f}."

        return (
            "Potential indirect impact based on version/source evidence, "
            f"but low direct overlap with declared usage (relevance={relevance:.2f})."
        )

    def generate_answer(self, query: str, retrieved: List[RetrievedDoc], impacts: List[Dict[str, Any]], profile: UserProfile) -> str:
        if not retrieved:
            return "No relevant evidence found for this upgrade path."

        severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        top_impacts = sorted(impacts, key=lambda x: severity_order[x["severity"]])[:4]

        lines = [
            f"Upgrade risk review for {profile.software} {profile.current_version} -> {profile.target_version}",
            "",
            "Do you care?",
        ]

        for item in top_impacts:
            lines.append(f"- [{item['severity'].upper()}] {item['title']}: {item['why_you_care']}")
            if item["fixes"]:
                lines.append(f"  Fix now: {item['fixes'][0]}")

        lines.append("")
        lines.append("What should you fix first?")
        for item in top_impacts:
            if item["severity"] in {"critical", "high"} and item["fixes"]:
                lines.append(f"- {item['fixes'][0]}")

        lines.append("")
        lines.append("Evidence:")
        for r in retrieved[:5]:
            lines.append(f"- {r.doc.title} ({r.doc.source_type}) - {r.doc.url}")

        return "\n".join(lines)

    def generate_baseline_answer(self, query: str, retrieved: List[RetrievedDoc], profile: UserProfile) -> str:
        if not retrieved:
            return "Baseline found no matching release-note items."

        lines = [
            f"Baseline summary for {profile.software} {profile.current_version} -> {profile.target_version}",
            "",
            "Potential changes:",
        ]
        for r in retrieved[:5]:
            lines.append(f"- {r.doc.title}: {r.doc.text[:140]}...")
        lines.append("")
        lines.append("Note: baseline does not filter by your stack usage.")
        return "\n".join(lines)

    def answer(self, query: str, profile: UserProfile) -> PipelineResult:
        baseline_docs = self.retrieve_baseline(query, profile)
        enhanced_docs = self.retrieve_enhanced(query, profile)
        impact_summary = self.classify_impact(enhanced_docs, profile)

        baseline = self.generate_baseline_answer(query, baseline_docs, profile)
        enhanced = self.generate_answer(query, enhanced_docs, impact_summary, profile)

        return PipelineResult(
            query=query,
            baseline_answer=baseline,
            enhanced_answer=enhanced,
            baseline_docs=baseline_docs,
            enhanced_docs=enhanced_docs,
            impact_summary=impact_summary,
        )


def retrieval_precision_recall_at_k(
    retrieved: List[RetrievedDoc],
    gold_ids: List[str],
    k: int,
) -> Tuple[float, float]:
    topk = retrieved[:k]
    topk_ids = [r.doc.id for r in topk]

    if not topk_ids:
        return 0.0, 0.0

    gold = set(gold_ids)
    hits = sum(1 for rid in topk_ids if rid in gold)
    precision = hits / len(topk_ids)
    recall = hits / len(gold) if gold else 0.0
    return precision, recall


def generation_grounding_score(answer: str, retrieved: List[RetrievedDoc]) -> float:
    answer_tokens = set(tokenize(answer))
    evidence_tokens = set()
    for r in retrieved[:5]:
        evidence_tokens.update(tokenize(r.doc.title))
        evidence_tokens.update(tokenize(r.doc.text[:400]))

    if not answer_tokens:
        return 0.0

    overlap = len(answer_tokens & evidence_tokens)
    return overlap / len(answer_tokens)


def generation_fix_coverage(answer: str, expected_fix_keywords: List[str]) -> float:
    if not expected_fix_keywords:
        return 1.0
    ans = answer.lower()
    hits = 0
    for k in expected_fix_keywords:
        if k.lower() in ans:
            hits += 1
    return hits / len(expected_fix_keywords)
