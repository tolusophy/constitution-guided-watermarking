"""Dataset and result-file helpers for constitution runs."""

import json
import os
from typing import Dict, List

from evaluation.dataset import C4Dataset


def load_prompts(dataset_cfg: Dict) -> List[str]:
    dataset = load_c4_dataset(dataset_cfg)
    prompts = [dataset.get_prompt(i) for i in range(dataset.prompt_nums)]
    return prompts[_dataset_offset(dataset_cfg):]


def load_natural_texts(dataset_cfg: Dict) -> List[str]:
    if dataset_cfg.get("type") in {"jsonl", "json_lines"}:
        return load_jsonl_texts(dataset_cfg)
    if dataset_cfg.get("type") in {"hf_disk", "huggingface_disk"}:
        return load_huggingface_texts(dataset_cfg)
    dataset = load_c4_dataset(dataset_cfg)
    natural_texts = [
        dataset.get_natural_text(i)
        for i in range(dataset.natural_text_nums)
    ]
    return natural_texts[_dataset_offset(dataset_cfg):]


def load_jsonl_texts(dataset_cfg: Dict) -> List[str]:
    offset = _dataset_offset(dataset_cfg)
    count = dataset_cfg.get("num_samples")
    stop = None if count is None else offset + int(count)
    field = dataset_cfg.get("text_field", "text")
    values = []
    with open(dataset_cfg["path"], encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index < offset:
                continue
            if stop is not None and index >= stop:
                break
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            if not isinstance(value, dict) or field not in value:
                raise ValueError(
                    f"{dataset_cfg['path']}:{index + 1} is missing text field {field!r}"
                )
            text = str(value[field]).strip()
            if text:
                values.append(text)
    return values


def load_huggingface_texts(dataset_cfg: Dict) -> List[str]:
    from datasets import DatasetDict, load_from_disk

    dataset = load_from_disk(dataset_cfg["path"])
    if isinstance(dataset, DatasetDict):
        split = dataset_cfg.get("split", "train")
        dataset = dataset[split]
    offset = _dataset_offset(dataset_cfg)
    count = dataset_cfg.get("num_samples")
    stop = len(dataset) if count is None else offset + int(count)
    stop = min(stop, len(dataset))
    field = dataset_cfg.get("text_field", "text")
    values = dataset.select(range(offset, stop))[field]
    return [str(value).strip() for value in values if str(value).strip()]


def load_c4_dataset(dataset_cfg: Dict) -> C4Dataset:
    dataset_type = dataset_cfg.get("type", "c4")
    if dataset_type != "c4":
        raise ValueError(f"Unsupported dataset type: {dataset_type}")
    offset = _dataset_offset(dataset_cfg)
    sample_count = dataset_cfg.get("num_samples")
    sample_count = int(sample_count) if sample_count is not None else None
    load_count = sample_count + offset if sample_count is not None else None
    return C4Dataset(dataset_cfg["path"], max_samples=load_count)


def _dataset_offset(dataset_cfg: Dict) -> int:
    return int(dataset_cfg.get("offset", dataset_cfg.get("start_index", 0)))


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def save_json(path: str, data) -> None:
    ensure_parent_dir(path)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def append_jsonl(path: str, record: Dict) -> None:
    ensure_parent_dir(path)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def reset_jsonl(path: str) -> None:
    ensure_parent_dir(path)
    with open(path, "w"):
        pass
