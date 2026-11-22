"""Deduplicate and validate constitution-conditioned scenario records."""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Set

from watermark_constitution.artifacts import stable_hash


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


class ScenarioCurator:
    def __init__(self, semantic_threshold: float = 0.92):
        self.semantic_threshold = float(semantic_threshold)
        self._fingerprints: Set[str] = set()
        self._token_sets: List[Set[str]] = []

    def accept(self, record: Dict[str, Any]) -> Dict[str, Any]:
        prompt = normalize_prompt(record.get("prompt", ""))
        if not prompt:
            return {**record, "curation_status": "rejected_empty"}
        fingerprint = stable_hash(prompt.lower())
        if fingerprint in self._fingerprints:
            return {**record, "curation_status": "rejected_exact_duplicate"}

        tokens = token_set(prompt)
        if any(jaccard(tokens, existing) >= self.semantic_threshold for existing in self._token_sets):
            return {**record, "curation_status": "rejected_semantic_duplicate"}

        self._fingerprints.add(fingerprint)
        self._token_sets.append(tokens)
        return {
            **record,
            "prompt": prompt,
            "prompt_id": fingerprint,
            "curation_status": "accepted",
        }


def curate(records: Iterable[Dict[str, Any]], semantic_threshold: float = 0.92):
    curator = ScenarioCurator(semantic_threshold=semantic_threshold)
    return [curator.accept(record) for record in records]


def normalize_prompt(prompt: str) -> str:
    return " ".join(str(prompt or "").split())


def token_set(text: str) -> Set[str]:
    return set(TOKEN_PATTERN.findall(text.lower()))


def jaccard(left: Set[str], right: Set[str]) -> float:
    if not left and not right:
        return 1.0
    return len(left & right) / max(1, len(left | right))
