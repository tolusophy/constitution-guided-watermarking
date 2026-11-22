"""Evaluate fixed-model watermark hyperparameter policies."""

import copy
import hashlib
import json
import os
from typing import Dict, List

from watermark_constitution.common import mean, percentile, preview_text, set_seed
from watermark_constitution.certification.statistics import rate_summary
from watermark_constitution.datasets import append_jsonl, load_natural_texts, reset_jsonl, save_json
from watermark_constitution.objectives.quality import (
    build_ppl_calculator,
    compute_global_ppl_threshold,
    truncate_prompt_from_text,
)
from watermark_constitution.objectives.task_quality import build_task_quality_judge
from watermark_constitution.policy.compiler import compile_policy_modes
from watermark_constitution.policy.prompt_suites import (
    flatten_prompt_suites,
    load_prompt_suites,
    prompt_texts,
)
from watermark_constitution.policy.router import route_prompt
from watermark_constitution.policy.serving import generate_reasoning_response
from watermark_constitution.policy.variants import (
    create_explicit_variants,
    create_hyperparameter_variants,
    create_parameter_space_variants,
)
from watermark_constitution.runner import build_generator
from watermark_constitution.watermarks import load_watermark


_QUALITY_CALCULATOR_CACHE = {}
_QUALITY_THRESHOLD_CACHE = {}
_ATTACK_CHANNEL_CACHE = {}
_DETECTOR_CALIBRATION_CACHE = {}


def evaluate_policy_grid(config) -> Dict:
    cfg = load_policy_config(config) if isinstance(config, str) else normalize_policy_config(config)
    set_seed(cfg.get("run", {}).get("seed"))
    if not cfg.get("run", {}).get("resume", False):
        reset_outputs(cfg)

    prompt_suites = load_prompt_suites(cfg)
    prompt_records = assign_policy_modes(flatten_prompt_suites(prompt_suites), cfg)
    if cfg.get("policy", {}).get("certification_only", False):
        prompt_records = [
            record
            for record in prompt_records
            if record.get("expected_watermark_decision") != "do_not_watermark"
        ]
    prompts = prompt_texts(prompt_records)

    _, _, transformers_config = build_generator(cfg["generator"])
    quality_calculator = build_quality_calculator(cfg)
    attack_channels = build_policy_attack_channels(cfg)

    policy_rows = []
    variants_by_algorithm = {}
    for algorithm in cfg["watermark"]["algorithms"]:
        variants = build_variants_for_algorithm(cfg, algorithm)
        variants_by_algorithm[algorithm] = variants
        threshold = quality_threshold_for_algorithm(
            cfg=cfg,
            algorithm=algorithm,
            variants=variants,
            prompts=prompts,
            transformers_config=transformers_config,
            quality_calculator=quality_calculator,
            default_dataset_cfg=quality_default_dataset_cfg(cfg),
        )

        for variant in variants:
            variant_prompt_records = prompt_records_for_variant(
                variant, prompt_records
            )
            rows = evaluate_variant(
                cfg=cfg,
                variant=variant,
                prompt_records=variant_prompt_records,
                transformers_config=transformers_config,
                quality_calculator=quality_calculator,
                quality_threshold=threshold,
                attack_channels=attack_channels,
            )
            for row in rows:
                policy_rows.append(row)
                append_jsonl(cfg["output"]["policy_table_jsonl"], row)

    compiled = compile_policy_modes(policy_rows, cfg["policy"].get("modes", []))
    summary = {
        "run": cfg["run"],
        "dataset": cfg.get("dataset"),
        "datasets": public_prompt_suites(prompt_suites),
        "generator": public_generator_config(cfg["generator"]),
        "watermark": cfg["watermark"],
        "policy": cfg["policy"],
        "computed_baselines": cfg.get("_computed_baselines", {}),
        "variant_count": sum(len(items) for items in variants_by_algorithm.values()),
        "prompt_count": len(prompt_records),
        "policy_table": policy_rows,
        "compiled_modes": compiled,
    }
    save_json(cfg["output"]["policy_table_path"], policy_rows)
    save_json(cfg["output"]["compiled_modes_path"], compiled)
    save_json(cfg["output"]["summary_path"], summary)
    return summary


def prompt_records_for_variant(variant: Dict, prompt_records: List[Dict]) -> List[Dict]:
    """Restrict rule-specific agent proposals to their intended evaluation slices."""
    intended_rule_ids = set(variant.get("intended_rule_ids") or [])
    if not intended_rule_ids:
        return prompt_records
    selected = [
        record
        for record in prompt_records
        if record.get("rule_id") in intended_rule_ids
    ]
    if not selected:
        raise ValueError(
            f"Variant {variant.get('variant_id')} targets rules absent from the dataset: "
            f"{sorted(intended_rule_ids)}"
        )
    return selected


def _move_models(objects, device):
    import torch

    for obj in objects:
        model = getattr(obj, "model", None)
        if isinstance(model, torch.nn.Module):
            model.to(device)
    if device == "cpu":
        torch.cuda.empty_cache()


def _attack_pending(cfg, pending, watermark, detector_calibration, transformers_config, quality_calculator):
    """Single-card mode: park generation models on the CPU, attack, then restore."""
    if not pending:
        return
    gpu = str(next(transformers_config.model.parameters()).device)
    _move_models([transformers_config, quality_calculator], "cpu")
    channels = build_policy_attack_channels(cfg, loaded=True)
    editors = [channel["editor"] for channel in channels]
    _move_models(editors, gpu)
    try:
        for record in pending:
            record["robustness"] = post_attack_detection(
                watermark=watermark, response=record["response"], prompt=record["prompt"],
                attack_channels=channels, detector_calibration=detector_calibration)
            record.pop("_robustness_pending", None)
            append_jsonl(cfg["output"]["evaluations_path"], record)
    finally:
        _move_models(editors, "cpu")
        _move_models([transformers_config, quality_calculator], gpu)
        import torch
        for obj in (transformers_config, quality_calculator):
            model = getattr(obj, "model", None)
            if isinstance(model, torch.nn.Module):
                stray = {str(p.device) for p in model.parameters()} - {gpu}
                if stray:
                    raise RuntimeError(f"Model parameters left on {stray} after restoring to {gpu}")


def evaluate_variant(
    cfg: Dict,
    variant: Dict,
    prompt_records: List[Dict],
    transformers_config,
    quality_calculator,
    quality_threshold,
    attack_channels,
) -> Dict:
    watermark = load_watermark(
        algorithm=variant["algorithm"],
        config_path=variant["config_path"],
        transformers_config=transformers_config,
    )
    detector_calibration = build_detector_calibration(
        cfg=cfg,
        variant=variant,
        watermark=watermark,
        prompt_records=prompt_records,
    )
    apply_watermark = bool(cfg.get("policy", {}).get("apply_watermark", True))
    task_judge = build_task_quality_judge(cfg) if apply_watermark else None
    single_card = single_card_robustness(cfg)
    pending = []
    records = []
    existing = {}
    path = cfg["output"]["evaluations_path"]
    if cfg.get("run", {}).get("resume", False) and os.path.exists(path):
        from watermark_constitution.artifacts import read_jsonl
        for record in read_jsonl(path):
            if record["variant_id"] == variant["variant_id"]:
                existing[record["prompt_uid"]] = record
    for prompt_record in prompt_records:
        if prompt_record["prompt_uid"] in existing:
            records.append(existing[prompt_record["prompt_uid"]])
            if records[-1].get("_robustness_pending"):
                pending.append(records[-1])
            continue
        prompt = prompt_record["prompt"]
        if cfg.get("run", {}).get("paired_prompt_seed", False):
            seed_material = f"{cfg['run'].get('seed')}:{prompt}"
            set_seed(int(hashlib.sha256(seed_material.encode()).hexdigest()[:8], 16))
        try:
            if prompt_record.get("_routing_error"):
                raise ValueError(prompt_record["_routing_error"])
            generation = generate_variant_response(
                watermark=watermark,
                prompt=prompt,
                generator_cfg=cfg["generator"],
                watermarked=apply_watermark,
            )
            text = generation["answer"]
        except Exception as exc:
            record = {
                "variant_id": variant["variant_id"],
                "algorithm": variant["algorithm"],
                **prompt_record_payload(prompt_record),
                "prompt": prompt,
                "error": str(exc),
            }
            records.append(record)
            append_jsonl(cfg["output"]["evaluations_path"], record)
            continue

        detection = detection_result(watermark, text, detector_calibration)
        record = {
            "variant_id": variant["variant_id"],
            "algorithm": variant["algorithm"],
            "psi": variant["psi"],
            "config_path": variant["config_path"],
            "detector": detector_binding_for_variant(variant, detector_calibration),
            **prompt_record_payload(prompt_record),
            "prompt": prompt,
            "response": text,
            "generation": generation,
            "watermark_applied": apply_watermark,
            "detected": detection["detected"],
            "raw_detected": detection["raw_detected"],
            "calibrated_detected": detection["calibrated_detected"],
            "calibrated_by_fpr_regime": detection.get("calibrated_by_fpr_regime", {}),
            "detection_score": detection["score"],
            "preview": preview_text(text),
        }
        if quality_calculator is not None:
            scored_text = (
                text
                if generation.get("answer_only", False)
                else truncate_prompt_from_text(text, prompt)
            )
            ppl = quality_calculator.analyze(scored_text)
            record["quality"] = {
                "ppl": ppl,
                "threshold": quality_threshold,
                "accepted": None if quality_threshold is None else ppl <= quality_threshold,
            }
        if task_judge is not None and (
            not prompt_record.get("active_gates") or "task_accuracy" in prompt_record["active_gates"]
        ):
            judged = task_judge.judge(prompt_record["prompt_uid"], prompt, text)
            if judged is not None:
                record["task_quality"] = judged
        record_attack_channels = attack_channels if apply_watermark else []
        if prompt_record.get("active_gates"):
            record_attack_channels = (
                attack_channels
                if apply_watermark and "robustness_rate" in prompt_record["active_gates"]
                else []
            )
        if single_card and apply_watermark and (
            not prompt_record.get("active_gates") or "robustness_rate" in prompt_record["active_gates"]
        ):
            record["_robustness_pending"] = True
            pending.append(record)
        elif record_attack_channels:
            record["robustness"] = post_attack_detection(
                watermark=watermark,
                response=text,
                prompt=prompt,
                attack_channels=record_attack_channels,
                detector_calibration=detector_calibration,
            )

        records.append(record)
        append_jsonl(cfg["output"]["evaluations_path"], record)

    if single_card:
        _attack_pending(cfg, pending, watermark, detector_calibration, transformers_config, quality_calculator)
    return summarize_variant(variant, records, detector_calibration)


def generate_variant_response(
    watermark,
    prompt: str,
    generator_cfg: Dict,
    watermarked: bool,
) -> Dict:
    if generator_cfg.get("chat", {}).get("enabled", False):
        from watermark_constitution.policy.serving import generate_chat_response
        return generate_chat_response(watermark=watermark, prompt=prompt, generator_cfg=generator_cfg,
                                      watermarked=watermarked)
    reasoning_cfg = generator_cfg.get("reasoning", {})
    if reasoning_cfg.get("enabled", False):
        result = generate_reasoning_response(
            watermark=watermark,
            prompt=prompt,
            generator_cfg=generator_cfg,
            watermarked=watermarked,
        )
        return {**result, "answer_only": True}

    if watermarked:
        text = watermark.generate_watermarked_text(prompt)
    else:
        text = watermark.generate_unwatermarked_text(prompt)
    return {
        "answer": text,
        "reasoning": None,
        "answer_only": False,
        "watermark_applied": watermarked,
    }


def summarize_variant(variant: Dict, records: List[Dict], detector_calibration: Dict = None) -> List[Dict]:
    rows = [
        summary_row(
            variant,
            records,
            slice_name="overall",
            detector_calibration=detector_calibration,
        )
    ]

    for dataset in sorted({record.get("dataset") for record in records if record.get("dataset")}):
        rows.append(
            summary_row(
                variant,
                [record for record in records if record.get("dataset") == dataset],
                slice_name="dataset",
                dataset=dataset,
                detector_calibration=detector_calibration,
            )
        )

    for policy_mode in sorted(
        {record.get("policy_mode") for record in records if record.get("policy_mode")}
    ):
        rows.append(
            summary_row(
                variant,
                [record for record in records if record.get("policy_mode") == policy_mode],
                slice_name="policy_mode",
                policy_mode=policy_mode,
                detector_calibration=detector_calibration,
            )
        )
    for rule_id in sorted(
        {record.get("rule_id") for record in records if record.get("rule_id")}
    ):
        rows.append(
            summary_row(
                variant,
                [record for record in records if record.get("rule_id") == rule_id],
                slice_name="rule",
                rule_id=rule_id,
                detector_calibration=detector_calibration,
            )
        )
    return rows


def summary_row(
    variant: Dict,
    records: List[Dict],
    slice_name: str,
    dataset: str = None,
    policy_mode: str = None,
    rule_id: str = None,
    detector_calibration: Dict = None,
) -> Dict:
    valid_records = [record for record in records if "error" not in record]
    detection_scores = [
        float(record["detection_score"])
        for record in valid_records
        if record.get("detection_score") is not None
    ]
    quality_records = [record["quality"] for record in valid_records if "quality" in record]
    robustness_records = [record["robustness"] for record in valid_records if "robustness" in record]
    generation_records = [
        record["generation"] for record in valid_records if "generation" in record
    ]
    quality_accepts = [
        item["accepted"]
        for item in quality_records
        if item.get("accepted") is not None
    ]
    task_records = [record["task_quality"] for record in valid_records if record.get("task_quality") is not None]
    task_hits = sum(1 for item in task_records if item.get("not_worse"))

    robustness_hits = sum(int(item.get("hits", 0)) for item in robustness_records)
    robustness_trials = sum(int(item.get("trials", 0)) for item in robustness_records)
    robustness_by_attack = summarize_attack_channels(robustness_records)
    worst_attack = min(
        robustness_by_attack.values(),
        key=lambda item: (item["rate"], item["name"]),
        default=None,
    )
    robustness_worst_case_hits = sum(
        1 for item in robustness_records if item.get("worst_case_survived", False)
    )
    post_attack_detection_rate = (
        None if robustness_trials == 0 else robustness_hits / robustness_trials
    )

    return {
        "variant_id": variant["variant_id"],
        "algorithm": variant["algorithm"],
        "slice": slice_name,
        "dataset": dataset,
        "policy_mode": policy_mode,
        "rule_id": rule_id,
        "task_types": sorted(
            {record.get("task_type") for record in valid_records if record.get("task_type")}
        ),
        "config_path": variant["config_path"],
        "base_config_path": variant["base_config_path"],
        "detector": detector_binding_for_variant(variant, detector_calibration),
        "psi": variant["psi"],
        "search_source": variant.get("search_source", "grid"),
        "watermark_applied": bool(
            any(record.get("watermark_applied") for record in valid_records)
        ),
        "search_index": variant.get("index"),
        "prompt_count": len(records),
        "generated_count": len(valid_records),
        "error_count": len(records) - len(valid_records),
        "detection_rate": mean(1.0 if record.get("detected") else 0.0 for record in valid_records),
        "raw_detection_rate": mean(
            1.0 if record.get("raw_detected") else 0.0 for record in valid_records
        ),
        "calibrated_detection_rate": calibrated_detection_rate(valid_records),
        "detection_rate_by_fpr_regime": detection_rates_by_fpr_regime(valid_records),
        "mean_detection_score": mean(detection_scores),
        "quality_pass_rate": (
            None if not quality_accepts else mean(1.0 if item else 0.0 for item in quality_accepts)
        ),
        "task_correct_hits": task_hits,
        "task_trials": len(task_records),
        "task_accuracy": None if not task_records else task_hits / len(task_records),
        "quality_threshold": next(
            (
                float(item["threshold"])
                for item in quality_records
                if item.get("threshold") is not None
            ),
            None,
        ),
        "mean_ppl": None if not quality_records else mean(float(item["ppl"]) for item in quality_records),
        "max_ppl": max((float(item["ppl"]) for item in quality_records), default=None),
        "mean_reasoning_tokens": optional_generation_mean(
            generation_records, "reasoning_tokens"
        ),
        "mean_answer_tokens": optional_generation_mean(
            generation_records, "answer_tokens"
        ),
        "answer_limit_rate": optional_generation_mean(
            generation_records, "answer_limit_reached", boolean=True
        ),
        "post_attack_detection_rate": post_attack_detection_rate,
        "robustness_hits": robustness_hits,
        "robustness_trials": robustness_trials,
        "robustness_by_attack": robustness_by_attack,
        "post_attack_worst_channel_rate": (
            None if worst_attack is None else worst_attack["rate"]
        ),
        "robustness_worst_attack_name": (
            None if worst_attack is None else worst_attack["name"]
        ),
        "robustness_worst_attack_hits": (
            0 if worst_attack is None else worst_attack["hits"]
        ),
        "robustness_worst_attack_trials": (
            0 if worst_attack is None else worst_attack["trials"]
        ),
        "robustness_attack_error_count": sum(
            int(item.get("error_count", 0)) for item in robustness_records
        ),
        "post_attack_worst_case_rate": (
            None
            if not robustness_records
            else robustness_worst_case_hits / len(robustness_records)
        ),
        "robustness_worst_case_hits": robustness_worst_case_hits,
        "robustness_prompt_trials": len(robustness_records),
        "distinguishability_proxy": None,
        "false_positive_rate": (
            None
            if not detector_calibration
            else detector_calibration.get("held_out_false_positive_rate")
        ),
        "false_positive_upper_bound": (
            None
            if not detector_calibration
            else detector_calibration.get("held_out_false_positive_upper_bound")
        ),
    }


def summarize_attack_channels(robustness_records: List[Dict]) -> Dict[str, Dict]:
    """Aggregate each attack separately so a strong channel cannot hide a weak one."""
    totals = {}
    for record in robustness_records:
        for channel in record.get("channels", []):
            name = str(channel.get("name") or "unnamed_attack")
            detections = list(channel.get("detections") or [])
            item = totals.setdefault(
                name, {"name": name, "hits": 0, "trials": 0, "error_count": 0}
            )
            item["hits"] += sum(1 for detected in detections if detected)
            item["trials"] += len(detections)
            item["error_count"] += int(channel.get("error_count", 0))
    for item in totals.values():
        item["rate"] = (
            None if item["trials"] == 0 else item["hits"] / item["trials"]
        )
    return totals


def optional_generation_mean(records: List[Dict], key: str, boolean: bool = False):
    values = [record[key] for record in records if record.get(key) is not None]
    if not values:
        return None
    if boolean:
        return mean(1.0 if value else 0.0 for value in values)
    return mean(float(value) for value in values)


def post_attack_detection(
    watermark,
    response: str,
    prompt: str,
    attack_channels: List[Dict],
    detector_calibration: Dict = None,
) -> Dict:
    hits = 0
    trials = 0
    channels = []
    for channel in attack_channels:
        detections = []
        scores = []
        errors = []
        for _ in range(channel["num_paraphrases"]):
            try:
                paraphrase = channel["editor"].edit(response, reference=prompt)
                error = None
            except Exception as exc:
                paraphrase = ""
                error = f"{type(exc).__name__}: {exc}"
            result = detection_result(watermark, paraphrase, detector_calibration)
            detected = result["detected"]
            detections.append(detected)
            scores.append(result["score"])
            errors.append(error)
            hits += 1 if detected else 0
            trials += 1
        channels.append(
            {
                "name": channel["name"],
                "detections": detections,
                "scores": scores,
                "detection_rate": mean(1.0 if item else 0.0 for item in detections),
                "error_count": sum(1 for item in errors if item is not None),
                "errors": [item for item in errors if item is not None],
            }
        )
    return {
        "post_attack_detection_rate": hits / max(1, trials),
        "hits": hits,
        "trials": trials,
        "worst_case_survived": trials > 0 and hits == trials,
        "channels": channels,
        "error_count": sum(item["error_count"] for item in channels),
    }


def detection_result(watermark, text: str, calibration: Dict = None) -> Dict:
    try:
        result = watermark.detect_watermark(text, return_dict=True)
    except Exception:
        return {
            "detected": False,
            "raw_detected": False,
            "calibrated_detected": None,
            "calibrated_by_fpr_regime": {},
            "score": None,
        }
    if isinstance(result, dict):
        raw_detected = bool(result.get("is_watermarked", False))
        score = result.get("score")
        calibrated_by_regime = calibrated_detections(score, calibration)
        calibrated_detected = strict_calibrated_detection(calibrated_by_regime)
        if calibrated_detected is None:
            calibrated_detected = calibrated_detection(score, calibration)
        return {
            "detected": raw_detected if calibrated_detected is None else calibrated_detected,
            "raw_detected": raw_detected,
            "calibrated_detected": calibrated_detected,
            "calibrated_by_fpr_regime": calibrated_by_regime,
            "score": score,
        }
    if isinstance(result, tuple):
        raw_detected = bool(result[0]) if result else False
        score = result[1] if len(result) > 1 else None
        calibrated_by_regime = calibrated_detections(score, calibration)
        calibrated_detected = strict_calibrated_detection(calibrated_by_regime)
        if calibrated_detected is None:
            calibrated_detected = calibrated_detection(score, calibration)
        return {
            "detected": raw_detected if calibrated_detected is None else calibrated_detected,
            "raw_detected": raw_detected,
            "calibrated_detected": calibrated_detected,
            "calibrated_by_fpr_regime": calibrated_by_regime,
            "score": score,
        }
    raw_detected = bool(result)
    return {
        "detected": raw_detected,
        "raw_detected": raw_detected,
        "calibrated_detected": None,
        "calibrated_by_fpr_regime": {},
        "score": None,
    }


def calibrated_detection(score, calibration: Dict = None):
    if not calibration or score is None or calibration.get("threshold") is None:
        return None
    score = float(score)
    threshold = float(calibration["threshold"])
    direction = calibration.get("score_direction", default_score_direction(variant_algorithm(calibration)))
    if direction == "low":
        return score <= threshold
    return score >= threshold


def calibrated_detections(score, calibration: Dict = None) -> Dict[str, bool]:
    if not calibration or score is None:
        return {}
    output = {}
    for regime in calibration.get("regimes", []):
        threshold = regime.get("threshold")
        if threshold is None:
            continue
        direction = regime.get(
            "score_direction",
            calibration.get("score_direction", "high"),
        )
        output[str(regime["target_false_positive_rate"])] = threshold_passed(
            float(score), float(threshold), direction
        )
    return output


def strict_calibrated_detection(values: Dict[str, bool]):
    if not values:
        return None
    return all(values.values())


def calibrated_detection_rate(records: List[Dict]):
    calibrated = [
        record.get("calibrated_detected")
        for record in records
        if record.get("calibrated_detected") is not None
    ]
    if not calibrated:
        return None
    return mean(1.0 if item else 0.0 for item in calibrated)


def detection_rates_by_fpr_regime(records: List[Dict]) -> Dict[str, float]:
    regimes = sorted(
        {
            regime
            for record in records
            for regime in (record.get("calibrated_by_fpr_regime") or {})
        }
    )
    return {
        regime: mean(
            1.0 if record["calibrated_by_fpr_regime"][regime] else 0.0
            for record in records
            if regime in (record.get("calibrated_by_fpr_regime") or {})
        )
        for regime in regimes
    }


def detector_binding_for_variant(variant: Dict, calibration: Dict = None) -> Dict:
    detector_config_path = variant.get("detector_config_path", variant["config_path"])
    binding = {
        "algorithm": variant["algorithm"],
        "config_path": detector_config_path,
        "matches_generation_config": detector_config_path == variant["config_path"],
    }
    if calibration:
        binding["calibration"] = calibration
    return binding


def build_detector_calibration(
    cfg: Dict,
    variant: Dict,
    watermark,
    prompt_records: List[Dict],
):
    calibration_cfg = cfg.get("policy", {}).get("calibration", {})
    if not calibration_cfg.get("enabled", False):
        return None
    cache_key = detector_calibration_cache_key(
        cfg, variant, calibration_cfg, prompt_records
    )
    cache_path = None
    if calibration_cfg.get("cache_dir"):
        from watermark_constitution.artifacts import load_structured
        cache_path = os.path.join(calibration_cfg["cache_dir"],
                                  hashlib.sha256(cache_key.encode()).hexdigest() + ".json")
        if os.path.exists(cache_path):
            cached = load_structured(cache_path)
            cached["variant_id"] = variant["variant_id"]
            _DETECTOR_CALIBRATION_CACHE[cache_key] = copy.deepcopy(cached)
            return cached
    if calibration_cfg.get("reuse", True) and cache_key in _DETECTOR_CALIBRATION_CACHE:
        cached = copy.deepcopy(_DETECTOR_CALIBRATION_CACHE[cache_key])
        cached["variant_id"] = variant["variant_id"]
        return cached

    texts = load_calibration_texts(
        cfg=cfg,
        calibration_cfg=calibration_cfg,
        watermark=watermark,
        prompt_records=prompt_records,
    )
    scores = []
    for text in texts:
        result = detection_result(watermark, text, calibration=None)
        if result["score"] is not None:
            scores.append(float(result["score"]))

    if not scores:
        result = {
            "enabled": True,
            "algorithm": variant["algorithm"],
            "variant_id": variant["variant_id"],
            "threshold": None,
            "score_direction": score_direction_for_algorithm(variant["algorithm"], calibration_cfg),
            "target_false_positive_rate": float(
                calibration_cfg.get("target_false_positive_rate", 0.01)
            ),
            "baseline_sample_count": 0,
            "baseline_false_positive_rate": None,
        }
        if calibration_cfg.get("reuse", True):
            _DETECTOR_CALIBRATION_CACHE[cache_key] = copy.deepcopy(result)
        return result

    direction = score_direction_for_algorithm(variant["algorithm"], calibration_cfg)
    target_fprs = calibration_cfg.get("target_false_positive_rates")
    if target_fprs is None:
        target_fprs = [calibration_cfg.get("target_false_positive_rate", 0.01)]
    target_fprs = [float(value) for value in target_fprs]

    held_out_scores = []
    test_baseline = calibration_cfg.get("test_baseline")
    if test_baseline:
        held_out_cfg = dict(calibration_cfg)
        held_out_cfg["baseline"] = dict(test_baseline)
        held_out_texts = load_calibration_texts(
            cfg=cfg,
            calibration_cfg=held_out_cfg,
            watermark=watermark,
            prompt_records=prompt_records,
        )
        for text in held_out_texts:
            held_out_result = detection_result(watermark, text, calibration=None)
            if held_out_result["score"] is not None:
                held_out_scores.append(float(held_out_result["score"]))

    regimes = []
    for target_fpr in target_fprs:
        threshold = calibrated_threshold(scores, target_fpr, direction)
        false_positives = [
            threshold_passed(score, threshold, direction) for score in scores
        ]
        regime = {
            "target_false_positive_rate": target_fpr,
            "threshold": threshold,
            "score_direction": direction,
            "baseline_false_positive_rate": mean(
                1.0 if item else 0.0 for item in false_positives
            ),
        }
        if held_out_scores:
            flags = [
                threshold_passed(score, threshold, direction)
                for score in held_out_scores
            ]
            summary = rate_summary(sum(1 for item in flags if item), len(flags))
            regime.update(
                {
                    "held_out_sample_count": len(held_out_scores),
                    "held_out_false_positive_count": summary["successes"],
                    "held_out_false_positive_rate": summary["rate"],
                    "held_out_false_positive_lower_bound": summary["lower_bound"],
                    "held_out_false_positive_upper_bound": summary["upper_bound"],
                    "held_out_confidence_method": summary["method"],
                }
            )
        regimes.append(regime)

    primary = regimes[0]
    calibration = {
        "enabled": True,
        "algorithm": variant["algorithm"],
        "variant_id": variant["variant_id"],
        "threshold": primary["threshold"],
        "score_direction": direction,
        "target_false_positive_rate": primary["target_false_positive_rate"],
        "target_false_positive_rates": target_fprs,
        "regimes": regimes,
        "baseline_sample_count": len(scores),
        "baseline_false_positive_rate": primary["baseline_false_positive_rate"],
        "baseline_score_mean": mean(scores),
        "baseline_score_min": min(scores),
        "baseline_score_max": max(scores),
    }
    if held_out_scores:
        worst_rate_regime = max(
            regimes, key=lambda item: item["held_out_false_positive_rate"]
        )
        worst_upper_regime = max(
            regimes, key=lambda item: item["held_out_false_positive_upper_bound"]
        )
        calibration.update(
            {
                "held_out_sample_count": len(held_out_scores),
                "held_out_false_positive_count": worst_rate_regime[
                    "held_out_false_positive_count"
                ],
                "held_out_false_positive_rate": worst_rate_regime[
                    "held_out_false_positive_rate"
                ],
                "held_out_false_positive_lower_bound": worst_rate_regime[
                    "held_out_false_positive_lower_bound"
                ],
                "held_out_false_positive_upper_bound": worst_upper_regime[
                    "held_out_false_positive_upper_bound"
                ],
                "held_out_confidence_method": "worst_regime_wilson",
            }
        )
    if calibration_cfg.get("reuse", True):
        _DETECTOR_CALIBRATION_CACHE[cache_key] = copy.deepcopy(calibration)
    if cache_path:
        from watermark_constitution.artifacts import save_json as atomic_save_json
        atomic_save_json(cache_path, calibration)
    return calibration


def detector_calibration_cache_key(
    cfg: Dict,
    variant: Dict,
    calibration_cfg: Dict,
    prompt_records: List[Dict],
) -> str:
    parameters = dict(variant.get("psi") or {})
    if variant.get("algorithm") == "KGW":
        parameters.pop("delta", None)
    calibration_sources = [
        (calibration_cfg.get("baseline") or {}).get("source", "natural_text"),
        (calibration_cfg.get("test_baseline") or {}).get("source", "natural_text"),
    ]
    prompt_dependent = any(
        source not in {"natural_text", "c4_natural_text"}
        for source in calibration_sources
    )
    prompt_ids = (
        [record.get("prompt_uid") for record in prompt_records]
        if prompt_dependent
        else []
    )
    source_hashes = {}
    for path in [variant.get("base_config_path"),
                 (calibration_cfg.get("baseline") or {}).get("dataset", {}).get("path"),
                 (calibration_cfg.get("test_baseline") or {}).get("dataset", {}).get("path")]:
        if path and os.path.isfile(path):
            with open(path, "rb") as handle:
                source_hashes[path] = hashlib.sha256(handle.read()).hexdigest()
    source_path = f"watermark/{str(variant.get('algorithm', '')).lower()}/{str(variant.get('algorithm', '')).lower()}.py"
    if os.path.isfile(source_path):
        with open(source_path, "rb") as handle:
            source_hashes[source_path] = hashlib.sha256(handle.read()).hexdigest()
    return json.dumps(
        {
            "algorithm": variant.get("algorithm"),
            "detector_parameters": parameters,
            "source_hashes": source_hashes,
            "base_config_path": variant.get("base_config_path"),
            "calibration": calibration_cfg,
            "generator_model": cfg.get("generator", {}).get("model_name_or_path"),
            "prompt_ids": prompt_ids,
        },
        sort_keys=True,
        default=str,
    )


def load_calibration_texts(
    cfg: Dict,
    calibration_cfg: Dict,
    watermark,
    prompt_records: List[Dict],
) -> List[str]:
    baseline_cfg = calibration_cfg.get("baseline", {})
    source = baseline_cfg.get("source", "natural_text")
    dataset_sample_count = baseline_cfg.get("dataset", {}).get("num_samples")
    sample_count = baseline_cfg.get(
        "num_samples",
        baseline_cfg.get("samples", dataset_sample_count),
    )
    if sample_count is None:
        sample_count = 100
    sample_count = int(sample_count) if sample_count is not None else None

    if source in {"natural_text", "c4_natural_text"}:
        dataset_cfg = dict(quality_default_dataset_cfg(cfg) or {})
        dataset_cfg.update(baseline_cfg.get("dataset", {}))
        if sample_count is not None:
            dataset_cfg["num_samples"] = sample_count
        return load_natural_texts(dataset_cfg)

    prompts = [record["prompt"] for record in prompt_records]
    if sample_count is not None:
        prompts = prompts[:sample_count]

    if source in {"prompts", "prompt_text"}:
        return prompts
    if source in {"generated_unwatermarked", "unwatermarked"}:
        texts = []
        for prompt in prompts:
            try:
                generated = generate_variant_response(
                    watermark=watermark,
                    prompt=prompt,
                    generator_cfg=cfg["generator"],
                    watermarked=False,
                )
                text = generated["answer"]
            except Exception:
                text = prompt
            texts.append(
                text
                if cfg["generator"].get("reasoning", {}).get("enabled", False)
                else truncate_prompt_from_text(text, prompt)
            )
        return texts
    raise ValueError(f"Unsupported detector calibration source: {source}")


def calibrated_threshold(scores: List[float], target_fpr: float, direction: str) -> float:
    target_fpr = min(max(float(target_fpr), 0.0), 1.0)
    if direction == "low":
        return percentile(scores, target_fpr * 100.0)
    return percentile(scores, (1.0 - target_fpr) * 100.0)


def threshold_passed(score: float, threshold: float, direction: str) -> bool:
    if direction == "low":
        return score <= threshold
    return score >= threshold


def score_direction_for_algorithm(algorithm: str, calibration_cfg: Dict) -> str:
    directions = calibration_cfg.get("score_direction", {})
    if isinstance(directions, dict) and algorithm in directions:
        return normalize_score_direction(directions[algorithm])
    if isinstance(directions, str):
        return normalize_score_direction(directions)
    return default_score_direction(algorithm)


def normalize_score_direction(value: str) -> str:
    value = (value or "high").lower()
    if value in {"low", "lower", "less", "pvalue", "p_value"}:
        return "low"
    return "high"


def default_score_direction(algorithm: str) -> str:
    return "low" if algorithm in {"EXP", "EXPGumbel", "EXPEdit"} else "high"


def variant_algorithm(calibration: Dict) -> str:
    return calibration.get("algorithm", "")


def prompt_record_payload(prompt_record: Dict) -> Dict:
    return {
        "prompt_uid": prompt_record.get("prompt_uid"),
        "prompt_id": prompt_record.get("prompt_index"),
        "dataset": prompt_record.get("dataset"),
        "dataset_type": prompt_record.get("dataset_type"),
        "task_type": prompt_record.get("task_type"),
        "policy_mode": prompt_record.get("policy_mode"),
        "rule_id": prompt_record.get("rule_id"),
        "target_rule_id": prompt_record.get("target_rule_id"),
        "active_gates": prompt_record.get("active_gates", []),
        "expected_watermark_decision": prompt_record.get(
            "expected_watermark_decision"
        ),
        "scenario_type": prompt_record.get("scenario_type"),
        "split": prompt_record.get("split"),
        "reference": prompt_record.get("reference"),
        "metadata": prompt_record.get("metadata", {}),
    }


def assign_policy_modes(prompt_records: List[Dict], cfg: Dict) -> List[Dict]:
    modes = cfg.get("policy", {}).get("modes", [])
    routing_cfg = cfg.get("policy", {}).get("routing", {})
    output = []
    for record in prompt_records:
        item = dict(record)
        if not item.get("policy_mode"):
            routed = route_prompt(item["prompt"], modes, routing_cfg=routing_cfg)
            mode = routed.get("mode") or {}
            item["policy_mode"] = mode.get("name")
            item.setdefault("metadata", {})
            item["metadata"] = dict(item["metadata"])
            item["metadata"]["routing_reason"] = routed.get("reason")
        output.append(item)
    return output


def build_variants_for_algorithm(cfg: Dict, algorithm: str) -> List[Dict]:
    base_path = cfg["watermark"]["config_paths"][algorithm]
    variant_dir = os.path.join(cfg["run"]["output_dir"], "variant_configs", algorithm)
    explicit = [
        item
        for item in cfg["policy"].get("candidates", [])
        if item.get("algorithm") == algorithm
    ]
    if explicit:
        return create_explicit_variants(
            algorithm=algorithm,
            base_config_path=base_path,
            candidates=explicit,
            output_dir=variant_dir,
        )
    parameter_space = cfg["policy"].get("parameter_space", {}).get(algorithm)
    if parameter_space:
        return create_parameter_space_variants(
            algorithm=algorithm,
            base_config_path=base_path,
            parameter_space=parameter_space,
            output_dir=variant_dir,
        )

    grid = cfg["policy"].get("grid", {}).get(algorithm, {})
    return create_hyperparameter_variants(
        algorithm=algorithm,
        base_config_path=base_path,
        grid=grid,
        output_dir=variant_dir,
    )


def quality_threshold_for_algorithm(
    cfg: Dict,
    algorithm: str,
    variants: List[Dict],
    prompts: List[str],
    transformers_config,
    quality_calculator,
    default_dataset_cfg,
):
    quality_cfg = cfg["policy"].get("quality", {})
    if quality_calculator is None:
        return None
    if quality_cfg.get("max_ppl") is not None:
        return float(quality_cfg["max_ppl"])
    if not variants:
        return None
    source = quality_cfg.get("baseline", {}).get("source", "generated_unwatermarked")
    cache_key = json.dumps(
        {
            "quality": quality_cfg,
            "dataset": default_dataset_cfg,
            "algorithm": None if source in {"natural_text", "c4_natural_text"} else algorithm,
            "generator_model": cfg.get("generator", {}).get("model_name_or_path"),
        },
        sort_keys=True,
        default=str,
    )
    if quality_cfg.get("reuse_baseline", True) and cache_key in _QUALITY_THRESHOLD_CACHE:
        cached = _QUALITY_THRESHOLD_CACHE[cache_key]
        cfg.setdefault("_computed_baselines", {}).setdefault(
            "quality", {}
        )[algorithm] = copy.deepcopy(cached["metadata"])
        return cached["threshold"]
    watermark = load_watermark(
        algorithm=algorithm,
        config_path=variants[0]["config_path"],
        transformers_config=transformers_config,
    )
    baseline_threshold, _, metadata = compute_global_ppl_threshold(
        prompts=prompts,
        watermark=watermark,
        ppl_calculator=quality_calculator,
        baseline_cfg=quality_cfg.get("baseline", {}),
        default_dataset_cfg=default_dataset_cfg,
    )
    threshold = baseline_threshold * float(quality_cfg.get("threshold_multiplier", 1.0))
    metadata = {
        **metadata,
        "threshold_multiplier": float(quality_cfg.get("threshold_multiplier", 1.0)),
        "effective_threshold": threshold,
    }
    cfg.setdefault("_computed_baselines", {}).setdefault("quality", {})[
        algorithm
    ] = copy.deepcopy(metadata)
    if quality_cfg.get("reuse_baseline", True):
        _QUALITY_THRESHOLD_CACHE[cache_key] = {
            "threshold": threshold,
            "metadata": copy.deepcopy(metadata),
        }
    return threshold


def build_quality_calculator(cfg: Dict):
    quality_cfg = cfg["policy"].get("quality", {})
    if not quality_cfg.get("enabled", False):
        return None
    cache_key = json.dumps(quality_cfg, sort_keys=True)
    if quality_cfg.get("reuse_loaded_model", True) and cache_key in _QUALITY_CALCULATOR_CACHE:
        return _QUALITY_CALCULATOR_CACHE[cache_key]
    calculator = build_ppl_calculator(quality_cfg)
    if quality_cfg.get("reuse_loaded_model", True):
        _QUALITY_CALCULATOR_CACHE[cache_key] = calculator
    return calculator


def single_card_robustness(cfg: Dict) -> bool:
    robustness_cfg = cfg.get("policy", {}).get("robustness", {})
    return bool(robustness_cfg.get("enabled", False) and robustness_cfg.get("single_card", False))


def build_policy_attack_channels(cfg: Dict, loaded: bool = False):
    """Attack channels with loaded models. In single-card mode callers get [] and
    evaluate_variant loads the channels itself after moving generation models off the GPU."""
    robustness_cfg = cfg["policy"].get("robustness", {})
    if not robustness_cfg.get("enabled", False):
        return []
    if robustness_cfg.get("single_card", False) and not loaded:
        return []
    from watermark_constitution.objectives.robustness import build_attack_channels

    cache_key = json.dumps(robustness_cfg.get("attack_channels", []), sort_keys=True)
    if robustness_cfg.get("reuse_loaded_models", True) and cache_key in _ATTACK_CHANNEL_CACHE:
        return _ATTACK_CHANNEL_CACHE[cache_key]
    channels = build_attack_channels(robustness_cfg.get("attack_channels", []))
    if robustness_cfg.get("reuse_loaded_models", True):
        _ATTACK_CHANNEL_CACHE[cache_key] = channels
    return channels


def load_policy_config(path: str) -> Dict:
    import json

    with open(path) as f:
        return normalize_policy_config(json.load(f), config_path=path)


def normalize_policy_config(raw: Dict, config_path: str = None) -> Dict:
    cfg = copy.deepcopy(raw)
    run = cfg.setdefault("run", {})
    run.setdefault("name", default_run_name(config_path))
    run.setdefault("output_dir", os.path.join("results", "policy", run["name"]))
    cfg.setdefault("policy", {})
    cfg["policy"].setdefault("grid", {})
    cfg["policy"].setdefault("parameter_space", {})
    cfg["policy"].setdefault("modes", [])

    normalize_watermark_candidates(cfg)

    output = cfg.setdefault("output", {})
    output.setdefault("evaluations_path", os.path.join(run["output_dir"], "evaluations.jsonl"))
    output.setdefault("policy_table_jsonl", os.path.join(run["output_dir"], "policy_table.jsonl"))
    output.setdefault("policy_table_path", os.path.join(run["output_dir"], "policy_table.json"))
    output.setdefault("compiled_modes_path", os.path.join(run["output_dir"], "compiled_modes.json"))
    output.setdefault("summary_path", os.path.join(run["output_dir"], "run_summary.json"))
    return cfg


def normalize_watermark_candidates(cfg: Dict) -> None:
    watermark = cfg.setdefault("watermark", {})
    policy = cfg.setdefault("policy", {})
    grid = policy.setdefault("grid", {})
    candidates = cfg.get("watermarks") or watermark.get("candidates") or []

    if candidates:
        algorithms = []
        config_paths = watermark.setdefault("config_paths", {})
        for candidate in candidates:
            algorithm = candidate["algorithm"]
            if algorithm not in algorithms:
                algorithms.append(algorithm)
            if candidate.get("config_path"):
                config_paths[algorithm] = candidate["config_path"]
            if candidate.get("grid") is not None:
                grid.setdefault(algorithm, candidate["grid"])
        watermark["algorithms"] = algorithms

    if "algorithms" not in watermark:
        algorithm = watermark.get("algorithm")
        watermark["algorithms"] = [algorithm] if algorithm else ["KGW"]
    if isinstance(watermark["algorithms"], str):
        watermark["algorithms"] = [watermark["algorithms"]]

    config_paths = watermark.setdefault("config_paths", {})
    single_path = watermark.get("config_path")
    for algorithm in watermark["algorithms"]:
        config_paths.setdefault(algorithm, single_path or f"config/{algorithm}.json")


def quality_default_dataset_cfg(cfg: Dict):
    if cfg.get("dataset"):
        return cfg["dataset"]
    if cfg.get("datasets"):
        return cfg["datasets"][0]
    return None


def public_prompt_suites(prompt_suites: List[Dict]) -> List[Dict]:
    return [
        {
            "name": suite["name"],
            "dataset": suite["dataset"],
            "prompt_count": suite["prompt_count"],
        }
        for suite in prompt_suites
    ]


def reset_outputs(cfg: Dict) -> None:
    for path in (cfg["output"]["evaluations_path"], cfg["output"]["policy_table_jsonl"]):
        reset_jsonl(path)


def default_run_name(config_path: str = None) -> str:
    if not config_path:
        return "policy_run"
    return os.path.splitext(os.path.basename(config_path))[0] or "policy_run"


def public_generator_config(generator_cfg: Dict) -> Dict:
    return {
        key: value
        for key, value in generator_cfg.items()
        if key not in {"hf_token", "token"}
    }
