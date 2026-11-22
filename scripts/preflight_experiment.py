#!/usr/bin/env python3
"""Fail fast on missing data, invalid gates, bindings, and agent endpoints."""

import argparse
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from watermark_constitution.artifacts import load_structured
from watermark_constitution.certification.bindings import resolve_certificate_bindings
from watermark_constitution.certification.registry import default_registry
from watermark_constitution.certification.statistics import rate_summary
from watermark_constitution.constitution import compile_constitution, load_provider_constitution


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--constitution", default="config/constitution.v1.yaml")
    parser.add_argument(
        "--evaluation-config",
        default="config/experiments/certification.kgw.qwen3_32b.json",
    )
    parser.add_argument(
        "--stage",
        choices=("scenario", "certification", "deployment"),
        default="certification",
    )
    parser.add_argument("--scenarios")
    parser.add_argument("--certificates")
    parser.add_argument("--check-agent-endpoints", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    errors = []
    warnings = []
    provider = load_provider_constitution(args.constitution)
    compiled = compile_constitution(provider)
    experiment = load_structured(args.evaluation_config)

    registry = default_registry()
    for algorithm in provider.watermarks:
        try:
            registry.get(algorithm)
        except KeyError as exc:
            errors.append(str(exc))

    dataset_reports = []
    if args.stage in {"certification", "deployment"}:
        policy = experiment.get("policy", {})
        calibration = policy.get("calibration", {})
        calibration_spec = (calibration.get("baseline") or {}).get("dataset")
        test_spec = (calibration.get("test_baseline") or {}).get("dataset")
        quality_spec = (policy.get("quality", {}).get("baseline") or {}).get("dataset")
        for name, spec in (
            ("detector_calibration", calibration_spec),
            ("detector_held_out", test_spec),
            ("quality_baseline", quality_spec),
        ):
            if spec:
                report = dataset_capacity(name, spec)
                dataset_reports.append(report)
                errors.extend(report["errors"])
        if calibration_spec and test_spec:
            overlap = split_overlap(calibration_spec, test_spec)
            if overlap:
                errors.append(
                    f"Detector calibration and held-out FPR ranges overlap: {overlap}"
                )
        held_out_count = int((test_spec or {}).get("num_samples", 0) or 0)
        fpr_gate = provider.gates.get("max_fpr_upper_bound")
        if held_out_count and fpr_gate is not None:
            best_upper = rate_summary(0, held_out_count)["upper_bound"]
            if best_upper > float(fpr_gate):
                errors.append(
                    "Held-out FPR sample is too small: even zero false positives "
                    f"gives a 95% upper bound of {best_upper:.6f}."
                )

    scenario_path = args.scenarios or experiment.get("dataset", {}).get("path")
    if args.stage in {"certification", "deployment"}:
        if not scenario_path or not os.path.isfile(scenario_path):
            errors.append(f"Scenario dataset does not exist: {scenario_path}")
    if args.stage == "deployment":
        if not args.certificates or not os.path.isdir(args.certificates):
            errors.append(f"Certificate directory does not exist: {args.certificates}")

    endpoint_reports = []
    if args.check_agent_endpoints:
        for role, config in agent_configs(provider, args.stage).items():
            endpoint_reports.append(check_agent_endpoint(role, config))
        errors.extend(
            report["error"] for report in endpoint_reports if report.get("error")
        )

    bindings = resolve_certificate_bindings(
        experiment,
        experiment.get("certification", {}).get("valid_for") or {},
    )
    report = {
        "status": "PASS" if not errors else "FAIL",
        "stage": args.stage,
        "constitution_version": compiled.version,
        "rules": [rule.rule_id for rule in compiled.rules],
        "bindings": bindings,
        "datasets": dataset_reports,
        "agent_endpoints": endpoint_reports,
        "warnings": warnings,
        "errors": errors,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if errors:
        raise SystemExit(1)


def dataset_capacity(name, spec):
    path = spec.get("path")
    errors = []
    available = None
    if not path or not os.path.exists(path):
        errors.append(f"{name} dataset does not exist: {path}")
    else:
        dataset_type = spec.get("type", "c4")
        if dataset_type in {"hf_disk", "huggingface_disk"}:
            from datasets import DatasetDict, load_from_disk

            dataset = load_from_disk(path)
            if isinstance(dataset, DatasetDict):
                dataset = dataset[spec.get("split", "train")]
            available = len(dataset)
        else:
            with open(path, encoding="utf-8") as handle:
                available = sum(1 for line in handle if line.strip())
        required = int(spec.get("offset", 0)) + int(spec.get("num_samples", 0) or 0)
        if available < required:
            errors.append(
                f"{name} needs {required} records including offset, but {path} has {available}."
            )
    return {
        "name": name,
        "path": path,
        "available": available,
        "offset": int(spec.get("offset", 0)),
        "requested": int(spec.get("num_samples", 0) or 0),
        "errors": errors,
    }


def split_overlap(left, right):
    if os.path.abspath(left.get("path", "")) != os.path.abspath(right.get("path", "")):
        return None
    left_start = int(left.get("offset", 0))
    right_start = int(right.get("offset", 0))
    left_end = left_start + int(left.get("num_samples", 0) or 0)
    right_end = right_start + int(right.get("num_samples", 0) or 0)
    start = max(left_start, right_start)
    end = min(left_end, right_end)
    return [start, end] if start < end else None


def agent_configs(provider, stage):
    if stage == "scenario":
        return {
            "scenario_generator": provider.scenario_generator,
            "applicability_critic": provider.applicability_critic,
        }
    if stage == "certification":
        return {"verification_agent": provider.verification_agent}
    return {"monitoring_agent": provider.monitoring_agent}


def check_agent_endpoint(role, config):
    if config.get("type") not in {"openai", "openai_compatible", "vllm"}:
        return {"role": role, "status": "not_remote"}
    base_url = os.getenv(config.get("base_url_env", ""), config.get("base_url", ""))
    url = base_url.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            status = response.status
        return {"role": role, "url": url, "status": status}
    except Exception as exc:
        return {"role": role, "url": url, "error": str(exc)}


if __name__ == "__main__":
    main()
