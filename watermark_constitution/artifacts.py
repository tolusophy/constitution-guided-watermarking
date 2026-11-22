"""Lightweight artifact I/O and versioning helpers."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List


def canonical_json(value: Any) -> str:
    """Return the deterministic JSON representation used for artifact hashes."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def stable_hash(value: Any, prefix: str = "sha256") -> str:
    digest = hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()
    return f"{prefix}:{digest}"


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_parent(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def save_json(path: str, value: Any) -> None:
    ensure_parent(path)
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=True)
        handle.write("\n")
    os.replace(temporary, path)


def append_jsonl(path: str, value: Dict[str, Any]) -> None:
    ensure_parent(path)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(canonical_json(value) + "\n")


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} must contain a JSON object")
            records.append(value)
    return records


def write_jsonl(path: str, values: Iterable[Dict[str, Any]]) -> None:
    ensure_parent(path)
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        for value in values:
            handle.write(canonical_json(value) + "\n")
    os.replace(temporary, path)


def load_structured(path: str) -> Any:
    extension = os.path.splitext(path)[1].lower()
    with open(path, encoding="utf-8") as handle:
        if extension in {".yaml", ".yml"}:
            try:
                import yaml
            except ImportError as exc:
                raise RuntimeError("PyYAML is required to load YAML configurations") from exc
            return yaml.safe_load(handle)
        return json.load(handle)


def run_manifest(run_type: str, inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Capture the inexpensive environment identity required to reproduce a run."""
    commit, dirty = git_identity()
    return {
        "run_type": run_type,
        "created_at": utc_now(),
        "inputs": inputs,
        "inputs_hash": stable_hash(inputs),
        "git_commit": commit,
        "git_dirty": dirty,
        "python": sys.version,
        "platform": platform.platform(),
        "slurm": {
            name: os.getenv(name)
            for name in (
                "SLURM_JOB_ID",
                "SLURM_JOB_NAME",
                "SLURM_JOB_NODELIST",
                "SLURM_CPUS_PER_TASK",
            )
            if os.getenv(name) is not None
        },
    }


def git_identity() -> tuple:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, None
