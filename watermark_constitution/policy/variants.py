"""Create watermark config variants from grids or agent parameter spaces."""

import itertools
import json
import os
from typing import Dict, Iterable, List


def create_hyperparameter_variants(
    algorithm: str,
    base_config_path: str,
    grid: Dict[str, Iterable],
    output_dir: str,
) -> List[Dict]:
    """Materialize one MarkLLM config JSON for each grid point."""
    os.makedirs(output_dir, exist_ok=True)
    with open(base_config_path) as f:
        base_config = json.load(f)

    names = list(grid.keys())
    values = [list(grid[name]) for name in names]
    if not names:
        values = [[]]

    variants = []
    for index, combo in enumerate(itertools.product(*values), start=1):
        params = dict(zip(names, combo))
        variant_config = dict(base_config)
        variant_config.update(params)
        variant_id = variant_identifier(algorithm, params, index)
        path = os.path.join(output_dir, f"{variant_id}.json")
        with open(path, "w") as f:
            json.dump(variant_config, f, indent=2)
        variants.append(
            {
                "variant_id": variant_id,
                "algorithm": algorithm,
                "config_path": path,
                "detector_config_path": path,
                "base_config_path": base_config_path,
                "psi": params,
                "index": index,
            }
        )
    return variants


def create_parameter_space_variants(
    algorithm: str,
    base_config_path: str,
    parameter_space: Dict,
    output_dir: str,
) -> List[Dict]:
    """Materialize configs from typed parameter domains.

    This is the agent-facing form. A provider/agent can say that a parameter is
    an integer domain, a continuous candidate list, or a choice set without
    hard-coding a tiny grid as the experiment's conceptual object.
    """
    grid = {
        name: parameter_values(spec)
        for name, spec in parameter_space.items()
        if is_search_parameter(spec)
    }
    variants = create_hyperparameter_variants(
        algorithm=algorithm,
        base_config_path=base_config_path,
        grid=grid,
        output_dir=output_dir,
    )
    for variant in variants:
        variant["parameter_space"] = parameter_space
        variant["search_source"] = "parameter_space"
    return variants


def create_explicit_variants(
    algorithm: str,
    base_config_path: str,
    candidates: Iterable[Dict],
    output_dir: str,
) -> List[Dict]:
    """Materialize exactly the configurations proposed by a verification agent."""
    os.makedirs(output_dir, exist_ok=True)
    with open(base_config_path) as f:
        base_config = json.load(f)
    variants = []
    seen = set()
    for index, candidate in enumerate(candidates, start=1):
        params = dict(candidate.get("parameters", candidate))
        fingerprint = json.dumps(params, sort_keys=True)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        variant_config = dict(base_config)
        variant_config.update(params)
        variant_id = variant_identifier(algorithm, params, index)
        path = os.path.join(output_dir, f"{variant_id}.json")
        with open(path, "w") as f:
            json.dump(variant_config, f, indent=2)
        variants.append(
            {
                "variant_id": variant_id,
                "algorithm": algorithm,
                "config_path": path,
                "detector_config_path": path,
                "base_config_path": base_config_path,
                "psi": params,
                "index": index,
                "search_source": "verification_agent",
                "intended_rule_ids": sorted(
                    set(candidate.get("intended_rule_ids") or [])
                ),
            }
        )
    return variants


def parameter_values(spec) -> List:
    if not isinstance(spec, dict):
        return list(spec) if isinstance(spec, (list, tuple)) else [spec]

    if "values" in spec:
        return list(spec["values"])

    param_type = spec.get("type", "choice")
    if param_type in {"integer", "int"}:
        start = int(spec["min"])
        stop = int(spec["max"])
        step = int(spec.get("step", 1))
        if step <= 0:
            raise ValueError("integer parameter_space step must be positive")
        return list(range(start, stop + 1, step))

    if param_type in {"float", "real"}:
        if "step" in spec:
            values = []
            value = float(spec["min"])
            stop = float(spec["max"])
            step = float(spec["step"])
            if step <= 0:
                raise ValueError("float parameter_space step must be positive")
            while value <= stop + 1e-12:
                values.append(round(value, 12))
                value += step
            return values
        if "num" in spec:
            count = int(spec["num"])
            if count <= 1:
                return [float(spec["min"])]
            start = float(spec["min"])
            stop = float(spec["max"])
            width = (stop - start) / (count - 1)
            return [round(start + idx * width, 12) for idx in range(count)]

    if param_type in {"choice", "categorical"} and "choices" in spec:
        return list(spec["choices"])

    raise ValueError(f"Unsupported parameter_space spec: {spec}")


def is_search_parameter(spec) -> bool:
    if not isinstance(spec, dict):
        return True
    return not bool(spec.get("fixed", False)) and spec.get("role", "search") == "search"


def variant_identifier(algorithm: str, params: Dict, index: int) -> str:
    if not params:
        return f"{algorithm.lower()}_default"
    pieces = [algorithm.lower()]
    for key in sorted(params):
        pieces.append(f"{safe_token(key)}_{safe_token(params[key])}")
    pieces.append(f"v{index}")
    return "_".join(pieces)


def safe_token(value) -> str:
    token = str(value).replace(".", "p").replace("-", "m")
    token = token.replace("/", "_").replace(" ", "_")
    return "".join(ch for ch in token if ch.isalnum() or ch == "_")
