"""Construction helpers for frozen clean/null reference artifacts."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Sequence

from watermark_constitution.artifacts import stable_hash


def normalize_reference_text(text: str) -> str:
    return str(text or "").strip()


def reference_text_id(text: str) -> str:
    return stable_hash({"text": normalize_reference_text(text)})


def partition_natural_texts(
    texts: Sequence[str],
    token_counts: Sequence[int],
    split_counts: Mapping[str, int],
    min_tokens: int,
    max_tokens: int,
    seed: int,
    source_name: str,
) -> Dict[str, List[Dict[str, Any]]]:
    if len(texts) != len(token_counts):
        raise ValueError("texts and token_counts must have equal lengths")
    if min_tokens < 1 or max_tokens < min_tokens:
        raise ValueError("invalid token-length interval")
    requested = sum(int(value) for value in split_counts.values())
    eligible = []
    seen = set()
    for source_index, (text, token_count) in enumerate(zip(texts, token_counts)):
        text = normalize_reference_text(text)
        token_count = int(token_count)
        if not text or not min_tokens <= token_count <= max_tokens:
            continue
        text_id = reference_text_id(text)
        if text_id in seen:
            continue
        seen.add(text_id)
        eligible.append(
            {
                "text_id": text_id,
                "text": text,
                "source_type": "natural_text",
                "source_name": source_name,
                "source_index": source_index,
                "token_count": token_count,
            }
        )
    if len(eligible) < requested:
        raise ValueError(
            f"Need {requested} eligible unique texts but found {len(eligible)}"
        )
    random.Random(seed).shuffle(eligible)
    output = {}
    cursor = 0
    for split, count in split_counts.items():
        count = int(count)
        records = []
        for item in eligible[cursor:cursor + count]:
            records.append({**item, "role": split})
        output[split] = records
        cursor += count
    return output


def stratified_prompt_sample(
    records: Iterable[Dict[str, Any]],
    count: int,
    seed: int,
) -> List[Dict[str, Any]]:
    groups = defaultdict(list)
    for record in records:
        target = tuple(record.get("target_rule_ids") or [record.get("target_rule_id")])
        groups[(target, record.get("scenario_type"))].append(dict(record))
    rng = random.Random(seed)
    keys = sorted(groups, key=str)
    for key in keys:
        rng.shuffle(groups[key])
    output = []
    while len(output) < int(count):
        progressed = False
        for key in keys:
            if groups[key] and len(output) < int(count):
                output.append(groups[key].pop())
                progressed = True
        if not progressed:
            break
    if len(output) < int(count):
        raise ValueError(f"Requested {count} prompts but only {len(output)} are available")
    return output


def assert_disjoint(splits: Mapping[str, Sequence[Dict[str, Any]]], id_field: str) -> None:
    owners = {}
    for split, records in splits.items():
        for record in records:
            identifier = record[id_field]
            if identifier in owners:
                raise ValueError(
                    f"{id_field} {identifier} appears in both {owners[identifier]} and {split}"
                )
            owners[identifier] = split


def token_summary(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    values = sorted(int(record["token_count"]) for record in records)
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "min": values[0],
        "median": values[len(values) // 2],
        "max": values[-1],
    }
