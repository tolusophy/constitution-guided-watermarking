"""Build auditable source bundles for watermark-verification agents."""

from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, Iterable, List

from watermark_constitution.artifacts import stable_hash


DEFAULT_MAX_FILE_BYTES = 512_000


def build_source_bundle(
    repository_root: str,
    algorithms: Iterable[Dict[str, Any]],
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> Dict[str, Any]:
    """Read the provider-selected implementations without adding theory summaries."""
    root = os.path.realpath(repository_root)
    bundled_algorithms: List[Dict[str, Any]] = []
    seen_names = set()
    for entry in algorithms:
        name = str(entry.get("name") or entry.get("algorithm") or "").strip()
        if not name:
            raise ValueError("Every source-bundle algorithm requires a name")
        if name in seen_names:
            raise ValueError(f"Duplicate source-bundle algorithm: {name}")
        seen_names.add(name)
        paths = (
            list(entry.get("paper_paths") or [])
            + list(entry.get("source_paths") or [])
            + list(entry.get("config_paths") or [])
        )
        if not paths:
            raise ValueError(f"Algorithm {name} has no implementation or config files")
        files = [
            _bundle_file(root, path, max_file_bytes=max_file_bytes)
            for path in dict.fromkeys(paths)
        ]
        bundled_algorithms.append({"name": name, "files": files})

    if not bundled_algorithms:
        raise ValueError("At least one watermark algorithm is required")
    identity = {
        "repository_root": root,
        "algorithms": [
            {
                "name": entry["name"],
                "files": [
                    {
                        "path": item["path"],
                        "sha256": item["sha256"],
                        "line_count": item["line_count"],
                    }
                    for item in entry["files"]
                ],
            }
            for entry in bundled_algorithms
        ],
    }
    return {
        "schema_version": "watermark_source_bundle/v1",
        **identity,
        "bundle_hash": stable_hash(identity),
        "algorithms": bundled_algorithms,
    }


def source_bundle_for_agent(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Return the exact line-numbered source presented to the reasoning agent."""
    return {
        "schema_version": bundle["schema_version"],
        "bundle_hash": bundle["bundle_hash"],
        "algorithms": bundle["algorithms"],
    }


def validate_source_citations(
    citations: Any,
    bundle: Dict[str, Any],
    algorithm: str,
) -> List[Dict[str, Any]]:
    """Reject unverifiable source claims while leaving scientific reasoning to the agent."""
    if not isinstance(citations, list) or not citations:
        raise ValueError(f"Proposal for {algorithm} requires source citations")
    available = {
        item["path"]: item
        for entry in bundle.get("algorithms") or []
        if entry.get("name") == algorithm
        for item in entry.get("files") or []
    }
    if not available:
        raise ValueError(f"Algorithm {algorithm} is absent from the source bundle")
    normalized = []
    for citation in citations:
        if not isinstance(citation, dict):
            raise TypeError("Every source citation must be an object")
        path = str(citation.get("path") or "")
        if path not in available:
            raise ValueError(f"Citation path is not bundled for {algorithm}: {path}")
        start = _positive_int(citation.get("start_line"), "start_line")
        end = _positive_int(citation.get("end_line", start), "end_line")
        if end < start or end > int(available[path]["line_count"]):
            raise ValueError(f"Invalid citation range {path}:{start}-{end}")
        claim = str(citation.get("claim") or "").strip()
        if not claim:
            raise ValueError(f"Citation {path}:{start}-{end} requires a claim")
        normalized.append(
            {"path": path, "start_line": start, "end_line": end, "claim": claim}
        )
    return normalized


def _bundle_file(root: str, relative_path: str, max_file_bytes: int) -> Dict[str, Any]:
    relative_path = str(relative_path).strip()
    if not relative_path or os.path.isabs(relative_path):
        raise ValueError(f"Source paths must be repository-relative: {relative_path}")
    path = os.path.realpath(os.path.join(root, relative_path))
    if os.path.commonpath([root, path]) != root:
        raise ValueError(f"Source path escapes repository root: {relative_path}")
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    size = os.path.getsize(path)
    if size > int(max_file_bytes):
        raise ValueError(f"Source file exceeds {max_file_bytes} bytes: {relative_path}")
    with open(path, "rb") as handle:
        raw = handle.read()
    text = raw.decode("utf-8")
    lines = text.splitlines()
    numbered = "\n".join(f"{index:5d} | {line}" for index, line in enumerate(lines, 1))
    normalized_path = os.path.relpath(path, root).replace(os.sep, "/")
    return {
        "path": normalized_path,
        "sha256": f"sha256:{hashlib.sha256(raw).hexdigest()}",
        "size_bytes": size,
        "line_count": len(lines),
        "numbered_content": numbered,
    }


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if parsed < 1 or parsed != float(value):
        raise ValueError(f"{name} must be a positive integer")
    return parsed
