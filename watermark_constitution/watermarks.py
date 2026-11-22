"""Watermark loading, detection, and key-variant helpers."""

import json
import os
from typing import Dict, Iterable


HASH_KEY_ALGORITHMS = {
    "KGW",
    "Unigram",
    "SWEET",
    "EWD",
    "EXP",
    "IE",
    "TS",
    "MorphMark",
}
KEY_ALGORITHMS = {"DIP", "Unbiased", "EXPEdit", "ITSEdit"}


def key_field_for_algorithm(algorithm: str) -> str:
    if algorithm in HASH_KEY_ALGORITHMS:
        return "hash_key"
    if algorithm in KEY_ALGORITHMS:
        return "key"
    if algorithm == "PF":
        return "salt_key"
    if algorithm == "SynthID":
        return "keys"
    raise ValueError(f"No key field mapping is known for algorithm: {algorithm}")


def load_watermark(algorithm: str, config_path: str, transformers_config):
    from watermark.auto_watermark import AutoWatermark

    return AutoWatermark.load(
        algorithm,
        algorithm_config=config_path,
        transformers_config=transformers_config,
    )


def detect_watermark(watermark, text: str) -> bool:
    try:
        result = watermark.detect_watermark(text, return_dict=True)
    except Exception:
        return False

    if isinstance(result, dict):
        return bool(result.get("is_watermarked", False))
    if isinstance(result, tuple) and result:
        return bool(result[0])
    return bool(result)


def create_key_variants(
    algorithm: str,
    base_config_path: str,
    keys: Iterable,
    output_dir: str,
) -> Dict[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    with open(base_config_path) as f:
        base_config = json.load(f)

    key_field = key_field_for_algorithm(algorithm)
    variant_paths = {}
    for key in keys:
        key_id = _key_id(key)
        variant_config = dict(base_config)
        if key_field == "keys":
            variant_config[key_field] = key if isinstance(key, list) else [key]
        else:
            variant_config[key_field] = key

        path = os.path.join(output_dir, f"{algorithm}_key_{key_id}.json")
        with open(path, "w") as f:
            json.dump(variant_config, f, indent=2)
        variant_paths[key_id] = path
    return variant_paths


def _key_id(key) -> str:
    if isinstance(key, list):
        return "_".join(str(part) for part in key)
    return str(key)

