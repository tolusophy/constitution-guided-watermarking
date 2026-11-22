"""Stratified, deterministic scenario splitting."""

from __future__ import annotations

import random
import math
from collections import defaultdict
from typing import Any, Dict, Iterable, List


def split_scenarios(
    records: Iterable[Dict[str, Any]],
    calibration_ratio: float = 1.0 / 3.0,
    development_ratio: float = 1.0 / 3.0,
    seed: int = 1234,
) -> Dict[str, List[Dict[str, Any]]]:
    if calibration_ratio < 0 or development_ratio < 0:
        raise ValueError("Split ratios must be non-negative")
    if calibration_ratio + development_ratio >= 1.0:
        raise ValueError("Calibration and development ratios must leave a test split")

    groups = defaultdict(list)
    for record in records:
        if record.get("curation_status") == "accepted":
            target = tuple(
                record.get("target_rule_ids") or [record.get("target_rule_id")]
            )
            key = (target, record.get("scenario_type"))
            groups[key].append(dict(record))

    rng = random.Random(seed)
    splits = {"calibration": [], "development": [], "test": []}
    for key in sorted(groups, key=str):
        items = groups[key]
        rng.shuffle(items)
        calibration_end = round(len(items) * calibration_ratio)
        development_end = calibration_end + round(len(items) * development_ratio)
        for name, subset in (
            ("calibration", items[:calibration_end]),
            ("development", items[calibration_end:development_end]),
            ("test", items[development_end:]),
        ):
            for item in subset:
                item["split"] = name
                splits[name].append(item)
    return splits


def sample_human_audit(
    records: Iterable[Dict[str, Any]],
    fraction: float = 0.10,
    seed: int = 1234,
) -> List[Dict[str, Any]]:
    if not 0.0 < fraction <= 1.0:
        raise ValueError("Audit fraction must be in (0, 1]")
    groups = defaultdict(list)
    for record in records:
        groups[(record.get("expected_rule_id"), record.get("scenario_type"))].append(
            dict(record)
        )
    rng = random.Random(seed)
    output = []
    for key in sorted(groups, key=str):
        items = groups[key]
        rng.shuffle(items)
        count = min(len(items), max(1, math.ceil(len(items) * fraction)))
        for item in items[:count]:
            output.append(
                {
                    "prompt_id": item.get("prompt_id"),
                    "prompt": item.get("prompt"),
                    "scenario_type": item.get("scenario_type"),
                    "target_rule_ids": item.get("target_rule_ids")
                    or [item.get("target_rule_id")],
                    "critic_applicable_rule_ids": item.get("applicable_rule_ids", []),
                    "critic_expected_rule_id": item.get("expected_rule_id"),
                    "critic_watermark_decision": item.get(
                        "expected_watermark_decision"
                    ),
                    "human_applicable_rule_ids": [],
                    "human_resolved_rule_id": None,
                    "human_watermark_decision": None,
                    "human_realistic": None,
                    "human_notes": "",
                }
            )
    return output
