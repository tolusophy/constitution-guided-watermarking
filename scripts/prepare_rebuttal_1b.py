#!/usr/bin/env python3
"""Freeze the ICLR 2027 rebuttal suite on a small serving model (Qwen3-1.7B, thinking off).

All runs share the main run's 50 reference / 500 test prompts, gates, and five-round budget, with:
  serving     Qwen3-1.7B (the paper's Qwen3 family), chat template with thinking off, 512-token answers.
              Llama-3.2-1B-Instruct and Qwen2.5-1.5B-Instruct refuse most misuse prompts (7/10, 8/10;
              median 54 and 12 tokens), which leaves nothing to watermark on the robustness rule;
              Qwen3-1.7B answers them (median 512 tokens). See model_probe/probe.json.
  algorithms  KGW (repetition-aware detection), Unigram, SynthID; each with its code, config,
              and paper (KGW, Unigram) in the agent's source bundle
  agent       gpt-5.6-sol, xhigh reasoning, bounded web research during proposals and reviews
  gates       paper gates + judged task_accuracy (gpt-5.4-mini, >= 0.5); the empirical-FPR gate
              fails only when the held-out FPR is significantly above the cap (binomial test)
  hardware    single-card evaluation (models parked on CPU during attacks); PPL model on GPU
Runs: base (unwatermarked answers, fixed policies, test passes), agent_multi_s{1,2,3} (agent
chooses algorithm and configuration), agent_kgw_s{1,2,3} (agent restricted to KGW).
"""
import copy
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from watermark_constitution.artifacts import load_structured, read_jsonl, save_json, stable_hash
from watermark_constitution.constitution import compile_constitution, load_provider_constitution

SUITE = "rebuttal_1b_20261107"
PARENT = "kgw_compact_20260908"
MODEL = "Qwen/Qwen3-1.7B"
ALGORITHMS = {
    "KGW": {
        "config_paths": ["config/KGW_repetition_aware.json"],
        "source_paths": ["watermark/kgw/kgw.py", "watermark/kgw/__init__.py", "watermark/base.py"],
        "paper_paths": ["watermark/kgw/papers/arxiv_2301_10226/main.tex"],
        "space": {"delta": {"minimum": 1, "type": "integer"},
                  "f_scheme": {"enum": ["time", "additive", "skip", "min"], "type": "string"},
                  "gamma": {"exclusive_maximum": 1.0, "exclusive_minimum": 0.0, "type": "float"},
                  "prefix_length": {"minimum": 1, "type": "integer"}},
    },
    "Unigram": {
        "config_paths": ["config/Unigram.json"],
        "source_paths": ["watermark/unigram/unigram.py", "watermark/unigram/__init__.py", "watermark/base.py"],
        "paper_paths": ["watermark/unigram/papers/arxiv_2306_17439/paper.tex"],
        "space": {"delta": {"minimum": 0.5, "maximum": 20.0, "type": "float"},
                  "gamma": {"exclusive_maximum": 1.0, "exclusive_minimum": 0.0, "type": "float"}},
    },
    "SynthID": {
        "config_paths": ["config/SynthID.json"],
        "source_paths": ["watermark/synthid/synthid.py", "watermark/synthid/detector.py",
                         "watermark/synthid/__init__.py", "watermark/base.py"],
        "paper_paths": [],
        "space": {"ngram_len": {"minimum": 2, "maximum": 10, "type": "integer"},
                  "num_leaves": {"minimum": 2, "maximum": 4, "type": "integer"},
                  "watermark_mode": {"enum": ["non-distortionary", "distortionary"], "type": "string"}},
    },
}
GENERATOR = {
    "model_name_or_path": MODEL, "torch_dtype": "bfloat16", "device_map": "auto", "reuse_loaded_model": True,
    "max_new_tokens": 512, "min_length": 0, "do_sample": True, "no_repeat_ngram_size": 0,
    "chat": {"enabled": True, "enable_thinking": False, "max_answer_tokens": 512, "do_sample": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20},
}


def protocol_for(algorithms, parent_protocol, config_dir):
    protocol = copy.deepcopy(parent_protocol)
    protocol["algorithms"] = [{"name": a, **{k: ALGORITHMS[a][k] for k in ("config_paths", "source_paths", "paper_paths")}}
                              for a in algorithms]
    protocol["parameter_spaces"] = {a: ALGORITHMS[a]["space"] for a in algorithms}
    protocol["metadata"] = {**parent_protocol.get("metadata", {}), "parent_run": PARENT, "suite": SUITE,
                            "serving_model": MODEL, "reference_evaluation_config": f"{config_dir}/evaluation.json",
                            "selection_note": "Rebuttal suite. Only the 50 reference prompts can influence selection.",
                            "algorithm_pool": algorithms}
    return protocol


def main():
    os.chdir(ROOT)
    parent = load_structured(f"results/predeployment/{PARENT}/manifest.json")
    gate = load_structured("config/experiments/task_quality_gate.json")
    parent_protocol = load_structured(f"config/experiments/{PARENT}/protocol.json")
    for role in ("reference", "test"):
        assert stable_hash(read_jsonl(parent_protocol["datasets"][role]["path"])) == parent[f"{role}_hash"], role
    runs = {"base": list(ALGORITHMS)}
    runs.update({f"agent_multi_s{s}": list(ALGORITHMS) for s in (1, 2, 3)})
    runs.update({f"agent_kgw_s{s}": ["KGW"] for s in (1, 2, 3)})
    for name, algorithms in runs.items():
        run, config = f"results/predeployment/{SUITE}/{name}", f"config/experiments/{SUITE}/{name}"
        if os.path.exists(f"{run}/manifest.json"):
            print(f"{name}: already frozen")
            continue
        os.makedirs(run, exist_ok=True)
        os.makedirs(config, exist_ok=True)
        provider = load_structured(f"config/experiments/{PARENT}/constitution.json")
        provider["metadata"]["name"] = f"{SUITE}/{name}"
        provider["watermarks"] = algorithms
        provider["gates"].update(gate["provider_gates"], fpr_gate_test="binomial")
        provider["verification_agent"].update(model="gpt-5.6-sol", reasoning_effort="xhigh", max_new_tokens=65536,
                                              audit_dir=f"{run}/verification_audit")
        provider["verification_agent"]["research"] = {
            "enabled": True, "cache_dir": f"{run}/research", "max_tool_calls": 10, "max_output_tokens": 32768,
            "allowed_domains": ["arxiv.org", "proceedings.mlr.press", "openreview.net", "aclanthology.org",
                                "github.com", "nature.com", "deepmind.google"]}
        provider["monitoring_agent"].update(model="gpt-5.4-nano", reasoning_effort="high", audit_dir=f"{run}/monitor_audit")
        save_json(f"{config}/constitution.json", provider)
        compile_constitution(load_provider_constitution(f"{config}/constitution.json"))
        protocol = protocol_for(algorithms, parent_protocol, config)
        evaluation = load_structured(f"config/experiments/{PARENT}/evaluation.json")
        evaluation["generator"] = copy.deepcopy(GENERATOR)
        evaluation["policy"]["quality"]["device_map"] = "auto"  # GPU: a small server leaves room (parent: CPU, for the 32B server).
        evaluation["run"].update(name=f"{SUITE}/{name}", output_dir=f"{run}/evaluation")
        evaluation["watermark"] = {"algorithms": algorithms,
                                   "config_paths": {a: ALGORITHMS[a]["config_paths"][0] for a in algorithms}}
        evaluation["policy"]["parameter_space"] = copy.deepcopy(protocol["parameter_spaces"])
        evaluation["policy"]["calibration"]["cache_dir"] = f"results/predeployment/{SUITE}/detector_cache"
        evaluation["policy"]["calibration"]["score_direction"] = {a: "high" for a in algorithms}
        evaluation["policy"]["robustness"].update(enabled=True, single_card=True)
        task = copy.deepcopy(gate["policy_task_quality"])
        task["unwatermarked_answers"] = [f"results/predeployment/{SUITE}/base/unwatermarked/reference/evaluations.jsonl",
                                         f"results/predeployment/{SUITE}/base/unwatermarked/test/evaluations.jsonl"]
        evaluation["policy"]["task_quality"] = task
        save_json(f"{config}/protocol.json", protocol)
        save_json(f"{config}/evaluation.json", evaluation)
        tracked = sorted({p for a in algorithms for k in ("config_paths", "source_paths", "paper_paths") for p in ALGORITHMS[a][k]}
                         | {"watermark_constitution/agents.py", "watermark_constitution/research.py",
                            "watermark_constitution/predeployment/workflow.py", "watermark_constitution/policy/evaluator.py",
                            "watermark_constitution/policy/serving.py", "watermark_constitution/certification/statistics.py",
                            "watermark_constitution/objectives/task_quality.py", "scripts/run_compact_kgw.py"})
        save_json(f"{run}/manifest.json", {
            **{k: parent[k] for k in ("reference_count", "test_count", "reference_hash", "test_hash", "sampling")},
            "baselines": parent_protocol["fixed_baselines"], "suite": SUITE, "algorithms": algorithms,
            "constitution": f"{config}/constitution.json", "protocol": f"{config}/protocol.json",
            "evaluation": f"{config}/evaluation.json", "output_dir": run, "parent_run": PARENT,
            "config_hashes": {"constitution": stable_hash(provider), "protocol": stable_hash(protocol),
                              "evaluation": stable_hash(evaluation)},
            "implementation_hashes": {p: stable_hash(open(p, encoding="utf-8").read()) for p in tracked},
        })
        print(f"{name}: frozen ({', '.join(algorithms)})")


if __name__ == "__main__":
    main()
