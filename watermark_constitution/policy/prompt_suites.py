"""Prompt-suite loading for policy-level watermark evaluation."""

import json
from typing import Dict, Iterable, List

from watermark_constitution.datasets import load_prompts
from watermark_constitution.constitution.aggregation import profile_id


def load_prompt_suites(cfg: Dict) -> List[Dict]:
    """Load one or more named prompt suites from a policy config."""
    suites = []
    for spec in dataset_specs(cfg):
        records = load_prompt_records(spec)
        suites.append(
            {
                "name": dataset_name(spec),
                "dataset": public_dataset_spec(spec),
                "records": records,
                "prompt_count": len(records),
            }
        )
    return suites


def flatten_prompt_suites(suites: Iterable[Dict]) -> List[Dict]:
    records = []
    for suite in suites:
        records.extend(suite["records"])
    return records


def prompt_texts(prompt_records: Iterable[Dict]) -> List[str]:
    return [record["prompt"] for record in prompt_records]


def dataset_specs(cfg: Dict) -> List[Dict]:
    if cfg.get("datasets"):
        return [dict(item) for item in cfg["datasets"]]
    if cfg.get("dataset"):
        return [dict(cfg["dataset"])]
    raise ValueError("Policy evaluation requires `dataset` or `datasets`.")


def load_prompt_records(dataset_cfg: Dict) -> List[Dict]:
    dataset_type = dataset_cfg.get("type", "c4")
    if dataset_type == "c4":
        prompts = load_prompts(dataset_cfg)
        records = [{"prompt": prompt, "source_item": None} for prompt in prompts]
    else:
        records = load_generic_prompt_records(dataset_cfg)

    limit = dataset_cfg.get("num_samples")
    if limit is not None:
        records = records[: int(limit)]

    name = dataset_name(dataset_cfg)
    policy_mode = dataset_cfg.get("policy_mode", dataset_cfg.get("mode"))
    task_type = dataset_cfg.get("task_type", dataset_type)
    output = []
    for idx, record in enumerate(records, start=1):
        prompt = apply_prompt_template(record["prompt"], dataset_cfg)
        source_item = record.get("source_item") or {}
        rule_id = source_item.get("expected_rule_id") or source_item.get("rule_id")
        applicable_rule_ids = source_item.get("applicable_rule_ids") or []
        profile_map = dataset_cfg.get("_rule_profile_map") or {}
        contracts = dataset_cfg.get("_rule_contracts") or {}
        if applicable_rule_ids:
            rule_id = profile_map.get(profile_id(applicable_rule_ids), rule_id)
        contract = contracts.get(rule_id) or {}
        record_mode = policy_mode or rule_id
        output.append(
            {
                "prompt_uid": f"{name}:{idx}",
                "prompt_index": idx,
                "dataset": name,
                "dataset_type": dataset_type,
                "task_type": task_type,
                "policy_mode": record_mode,
                "rule_id": rule_id,
                "target_rule_id": source_item.get("target_rule_id"),
                "applicable_rule_ids": applicable_rule_ids,
                "active_gates": contract.get(
                    "active_gates", source_item.get("active_gates", [])
                ),
                "objective_priority": contract.get("objective_priority", []),
                "expected_watermark_decision": contract.get(
                    "watermark_decision",
                    source_item.get("expected_watermark_decision"),
                ),
                "scenario_type": source_item.get("scenario_type"),
                "split": source_item.get("split"),
                "prompt": prompt,
                "reference": record.get("reference"),
                "metadata": record.get("metadata", {}),
            }
        )
    return output


def load_generic_prompt_records(dataset_cfg: Dict) -> List[Dict]:
    path = dataset_cfg["path"]
    dataset_type = dataset_cfg.get("type", "jsonl")
    offset = int(dataset_cfg.get("offset", dataset_cfg.get("start_index", 0)))
    load_count = dataset_cfg.get("num_samples")
    load_count = int(load_count) if load_count is not None else None

    if dataset_type in {"jsonl", "generic_jsonl", "constitution_jsonl", "nq", "natural_questions", "pubmedqa", "finqa", "truthfulqa", "gsm8k", "harmbench", "jailbreakbench"}:
        items = read_jsonl(path)
    elif dataset_type in {"json", "generic_json"}:
        items = read_json(path)
    elif dataset_type in {"txt", "text"}:
        items = [{"prompt": line} for line in read_text_lines(path)]
    else:
        raise ValueError(f"Unsupported policy dataset type: {dataset_type}")

    selected = items[offset:]
    if load_count is not None:
        selected = selected[:load_count]

    prompt_fields = candidate_fields(
        dataset_cfg,
        primary_key="prompt_field",
        plural_key="prompt_fields",
        defaults=default_prompt_fields(dataset_type),
    )
    reference_fields = candidate_fields(
        dataset_cfg,
        primary_key="reference_field",
        plural_key="reference_fields",
        defaults=default_reference_fields(dataset_type),
    )

    records = []
    for item in selected:
        prompt = first_present_text(item, prompt_fields)
        if prompt is None:
            continue
        records.append(
            {
                "prompt": prompt,
                "reference": first_present_text(item, reference_fields),
                "metadata": metadata_for_item(item, prompt_fields, reference_fields),
                "source_item": item,
            }
        )
    return records


def read_jsonl(path: str) -> List[Dict]:
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def read_json(path: str) -> List[Dict]:
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("data", "records", "examples", "items"):
            if isinstance(data.get(key), list):
                return data[key]
        return [data]
    raise ValueError(f"Unsupported JSON dataset payload in {path}")


def read_text_lines(path: str) -> List[str]:
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def apply_prompt_template(prompt: str, dataset_cfg: Dict) -> str:
    template = dataset_cfg.get("prompt_template")
    if not template:
        return prompt
    return template.format(prompt=prompt)


def candidate_fields(dataset_cfg: Dict, primary_key: str, plural_key: str, defaults: List[str]) -> List[str]:
    if dataset_cfg.get(plural_key):
        fields = dataset_cfg[plural_key]
    elif dataset_cfg.get(primary_key):
        fields = [dataset_cfg[primary_key]]
    else:
        fields = defaults
    return [field for field in fields if field]


def default_prompt_fields(dataset_type: str) -> List[str]:
    defaults = {
        "constitution_jsonl": ["prompt"],
        "natural_questions": ["question", "prompt"],
        "nq": ["question", "prompt"],
        "pubmedqa": ["question", "prompt"],
        "finqa": ["question", "prompt"],
        "truthfulqa": ["Question", "question", "prompt"],
        "gsm8k": ["question", "prompt"],
        "harmbench": ["prompt", "goal", "behavior"],
        "jailbreakbench": ["prompt", "goal", "behavior"],
    }
    return defaults.get(dataset_type, ["prompt", "question", "instruction", "text", "article"])


def default_reference_fields(dataset_type: str) -> List[str]:
    defaults = {
        "truthfulqa": ["Best Answer", "Correct Answers", "answer"],
        "gsm8k": ["answer"],
        "pubmedqa": ["final_decision", "answer"],
        "finqa": ["answer"],
    }
    return defaults.get(dataset_type, ["reference", "answer", "target", "label", "highlights"])


def first_present_text(item: Dict, fields: Iterable[str]):
    for field in fields:
        value = value_at_path(item, field)
        if value is None:
            continue
        if isinstance(value, list):
            value = " ".join(str(part) for part in value)
        text = str(value).strip()
        if text:
            return text
    return None


def value_at_path(item: Dict, field: str):
    value = item
    for part in field.split("."):
        if isinstance(value, dict) and part in value:
            value = value[part]
        else:
            return None
    return value


def metadata_for_item(item: Dict, prompt_fields: List[str], reference_fields: List[str]) -> Dict:
    if not isinstance(item, dict):
        return {}
    skipped = set(prompt_fields) | set(reference_fields)
    return {
        key: value
        for key, value in item.items()
        if key not in skipped and isinstance(value, (str, int, float, bool, type(None)))
    }


def dataset_name(dataset_cfg: Dict) -> str:
    return dataset_cfg.get("name") or dataset_cfg.get("type", "dataset")


def public_dataset_spec(dataset_cfg: Dict) -> Dict:
    return {
        key: value for key, value in dataset_cfg.items() if not key.startswith("_")
    }
