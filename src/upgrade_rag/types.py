from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class Document:
    id: str
    software: str
    version_from: str
    version_to: str
    source_type: str
    title: str
    text: str
    url: str
    components: List[str] = field(default_factory=list)
    apis: List[str] = field(default_factory=list)
    frameworks: List[str] = field(default_factory=list)
    symptoms: List[str] = field(default_factory=list)
    fixes: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievedDoc:
    doc: Document
    score: float
    retrieval_breakdown: Dict[str, float] = field(default_factory=dict)


@dataclass
class UserProfile:
    software: str
    current_version: str
    target_version: str
    used_components: List[str] = field(default_factory=list)
    used_apis: List[str] = field(default_factory=list)
    frameworks: List[str] = field(default_factory=list)
    deployment: List[str] = field(default_factory=list)
    risk_tolerance: str = "medium"


@dataclass
class PipelineResult:
    query: str
    baseline_answer: str
    enhanced_answer: str
    baseline_docs: List[RetrievedDoc]
    enhanced_docs: List[RetrievedDoc]
    impact_summary: List[Dict[str, Any]]
