from __future__ import annotations

import json
from pathlib import Path
from typing import List

from .types import Document


def load_documents(path: str) -> List[Document]:
    docs: List[Document] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        docs.append(
            Document(
                id=raw["id"],
                software=raw["software"],
                version_from=raw["version_from"],
                version_to=raw["version_to"],
                source_type=raw["source_type"],
                title=raw["title"],
                text=raw["text"],
                url=raw["url"],
                components=raw.get("components", []),
                apis=raw.get("apis", []),
                frameworks=raw.get("frameworks", []),
                symptoms=raw.get("symptoms", []),
                fixes=raw.get("fixes", []),
                tags=raw.get("tags", []),
                metadata=raw.get("metadata", {}),
            )
        )
    return docs
