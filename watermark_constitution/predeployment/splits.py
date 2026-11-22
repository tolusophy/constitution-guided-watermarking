"""Deterministic search/validation partitioning for predeployment prompts."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Tuple

from watermark_constitution.artifacts import stable_hash
from watermark_constitution.constitution.aggregation import aggregate_rule_requirements
from watermark_constitution.constitution.schema import CompiledConstitution


def split_predeployment_prompts(
    records: Iterable[Dict[str, Any]],
    constitution: CompiledConstitution,
    search_per_contract: int = 10,
    seed: int = 1234,
) -> Dict[str, Any]:
    """Build a small search set and disjoint validation remainder by policy contract."""
    if search_per_contract < 1:
        raise ValueError("search_per_contract must be positive")

    indexed_records = []
    owners = {}
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for index, raw in enumerate(records):
        record = dict(raw)
        identifier = record.get("prompt_id") or stable_hash(
            {"prompt": record.get("prompt"), "source_index": index}
        )
        if identifier in owners:
            raise ValueError(f"Duplicate prompt identifier: {identifier}")
        owners[identifier] = index
        contract_id = contract_id_for_record(record, constitution)
        item = {
            "index": index,
            "identifier": identifier,
            "contract_id": contract_id,
            "record": record,
        }
        indexed_records.append(item)
        groups[contract_id].append(item)

    selected_ids = set()
    contract_counts = {}
    for contract_id in sorted(groups):
        group = groups[contract_id]
        search_count = search_count_for_group(len(group), search_per_contract)
        selected = representative_contract_sample(
            group, count=search_count, seed=seed, contract_id=contract_id
        )
        selected_ids.update(item["identifier"] for item in selected)
        contract_counts[contract_id] = {
            "total": len(group),
            "search": search_count,
            "validation": len(group) - search_count,
        }

    search = [
        item["record"] for item in indexed_records if item["identifier"] in selected_ids
    ]
    validation = [
        item["record"] for item in indexed_records if item["identifier"] not in selected_ids
    ]
    validation_ids = {
        item["identifier"]
        for item in indexed_records
        if item["identifier"] not in selected_ids
    }
    if selected_ids & validation_ids:
        raise AssertionError("Search and validation prompts must be disjoint")

    return {
        "search": search,
        "validation": validation,
        "contract_counts": contract_counts,
        "search_count": len(search),
        "validation_count": len(validation),
        "input_count": len(indexed_records),
        "seed": int(seed),
        "search_per_contract": int(search_per_contract),
    }


def contract_id_for_record(
    record: Dict[str, Any], constitution: CompiledConstitution
) -> str:
    applicable = list(record.get("applicable_rule_ids") or [])
    if not applicable:
        fallback = record.get("expected_rule_id") or record.get("rule_id")
        applicable = [fallback] if fallback else []
    if not applicable:
        raise ValueError("Every predeployment prompt requires an applicable rule")
    aggregate = aggregate_rule_requirements(constitution, applicable)
    normalized = aggregate["applicable_rule_ids"]
    if not normalized:
        raise ValueError("Applicable rules produced an empty policy contract")
    return normalized[0] if len(normalized) == 1 else aggregate["profile_id"]


def search_count_for_group(group_size: int, requested: int) -> int:
    """Use the requested count when possible and retain half of each rare profile."""
    if group_size < 1:
        return 0
    if group_size >= requested * 2:
        return requested
    return max(1, group_size // 2)


def representative_contract_sample(
    items: List[Dict[str, Any]],
    count: int,
    seed: int,
    contract_id: str,
) -> List[Dict[str, Any]]:
    """Round-robin across scenario and requested answer-length strata."""
    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for item in items:
        record = item["record"]
        key = (
            str(record.get("scenario_type") or "unspecified"),
            str(record.get("expected_answer_length") or "unspecified"),
        )
        buckets[key].append(item)

    rng = random.Random(f"{seed}:{contract_id}")
    keys = sorted(buckets)
    for key in keys:
        rng.shuffle(buckets[key])
    selected = []
    while len(selected) < count:
        progressed = False
        for key in keys:
            if buckets[key] and len(selected) < count:
                selected.append(buckets[key].pop())
                progressed = True
        if not progressed:
            break
    if len(selected) != count:
        raise ValueError(
            f"Contract {contract_id} requested {count} prompts but supplied {len(selected)}"
        )
    return selected
