"""Resolve reproducible model, tokenizer, watermark, and decoding bindings."""

from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, Iterable

from watermark_constitution.artifacts import load_structured, stable_hash


AUTO_VALUES = {None, "", "auto", "development"}


def resolve_certificate_bindings(
    experiment_config: Dict[str, Any],
    requested: Dict[str, Any] = None,
    code_root: str = None,
) -> Dict[str, Any]:
    requested = dict(requested or {})
    generator = dict(experiment_config.get("generator") or {})
    watermark = dict(experiment_config.get("watermark") or {})
    code_root = os.path.abspath(code_root or os.getcwd())

    generated = {
        "serving_model": generator.get("model_name_or_path"),
        "tokenizer_hash": stable_hash(tokenizer_identity(generator)),
        "watermark_implementation_hash": watermark_implementation_hash(
            watermark, code_root
        ),
        "decoding_policy_hash": stable_hash(decoding_identity(generator)),
    }
    output = {}
    for name, generated_value in generated.items():
        value = requested.get(name)
        output[name] = generated_value if value in AUTO_VALUES else value
    for name, value in requested.items():
        if name not in output:
            output[name] = value
    if not output.get("serving_model"):
        raise ValueError("A serving model is required for certificate binding")
    return output


def tokenizer_identity(generator: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "model_name_or_path": generator.get("model_name_or_path"),
        "tokenizer_name_or_path": generator.get(
            "tokenizer_name_or_path", generator.get("model_name_or_path")
        ),
        "revision": generator.get("revision"),
        "tokenizer_revision": generator.get("tokenizer_revision"),
        "trust_remote_code": bool(generator.get("trust_remote_code", False)),
    }


def decoding_identity(generator: Dict[str, Any]) -> Dict[str, Any]:
    excluded = {
        "device_map",
        "hf_token",
        "reuse_loaded_model",
        "token",
        "torch_dtype",
    }
    return {key: value for key, value in generator.items() if key not in excluded}


def watermark_implementation_hash(
    watermark_config: Dict[str, Any],
    code_root: str,
) -> str:
    files = []
    implementation_root = os.path.join(code_root, "watermark")
    if os.path.isdir(implementation_root):
        for root, directories, names in os.walk(implementation_root):
            directories[:] = sorted(
                name for name in directories if name != "__pycache__"
            )
            for name in sorted(names):
                if name.endswith(".py"):
                    files.append(os.path.join(root, name))
    config_values = {}
    for algorithm, path in sorted((watermark_config.get("config_paths") or {}).items()):
        config_values[algorithm] = load_structured(resolve_path(path, code_root))
    return hash_file_bundle(files, code_root, extra={"configs": config_values})


def hash_file_bundle(
    paths: Iterable[str],
    root: str,
    extra: Dict[str, Any] = None,
) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        relative = os.path.relpath(path, root).replace(os.sep, "/")
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        digest.update(b"\0")
    digest.update(stable_hash(extra or {}).encode("ascii"))
    return f"sha256:{digest.hexdigest()}"


def resolve_path(path: str, root: str) -> str:
    return path if os.path.isabs(path) else os.path.join(root, path)
