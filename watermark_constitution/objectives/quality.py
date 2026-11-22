"""Quality objective implementation based on perplexity."""

import random
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from watermark_constitution.common import percentile, resolve_torch_dtype
from watermark_constitution.datasets import load_natural_texts
from watermark_constitution.logging import Back, print_colored
from watermark_constitution.objectives.base import Objective, ObjectiveScore


class PPLCalculator:
    """Perplexity calculator for candidate quality analysis."""

    def __init__(self, model, tokenizer) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device

    def analyze(self, text: str) -> float:
        if not text:
            return float("inf")
        encoded = self.tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        )["input_ids"][0]
        if encoded.numel() < 2:
            return float("inf")

        # Read the device on each call: single-card evaluation moves the model between CPU and GPU.
        encoded = encoded.to(next(self.model.parameters()).device)
        criterion = torch.nn.CrossEntropyLoss()
        with torch.inference_mode():
            logits = self.model(torch.unsqueeze(encoded, 0), return_dict=True).logits[0]
            loss = criterion(logits[:-1], encoded[1:])
        return torch.exp(loss).item()


def truncate_prompt_from_text(text: str, prompt: str) -> str:
    """Match MarkLLM's TruncatePromptTextEditor behavior."""
    if prompt is None:
        return text
    return " ".join(text.split()[len(prompt.split()):])


class QualityObjective(Objective):
    name = "quality"

    def __init__(self, cfg: Dict) -> None:
        self.cfg = cfg
        self.calculator = None
        self.ppl_threshold = None
        self.ppl_samples = []
        self.ppl_baseline = {}
        self._baseline_cache = {}

    def prepare(self, context: Dict) -> None:
        if self.calculator is None:
            self.calculator = build_ppl_calculator(self.cfg)

        algorithm = context.get("algorithm", "__default__")
        if algorithm in self._baseline_cache:
            cached = self._baseline_cache[algorithm]
            self.ppl_threshold = cached["ppl_threshold"]
            self.ppl_samples = cached["ppl_samples"]
            self.ppl_baseline = cached["ppl_baseline"]
        else:
            baseline_cfg = self.cfg.get("baseline", {})
            baseline_threshold, self.ppl_samples, self.ppl_baseline = compute_global_ppl_threshold(
                prompts=context["prompts"],
                watermark=context["watermark"],
                ppl_calculator=self.calculator,
                baseline_cfg=baseline_cfg,
                default_dataset_cfg=context["config"].get("dataset"),
            )
            threshold_multiplier = float(self.cfg.get("threshold_multiplier", 1.0))
            self.ppl_threshold = baseline_threshold * threshold_multiplier
            if self.cfg.get("max_ppl") is not None:
                self.ppl_threshold = float(self.cfg["max_ppl"])
            self._baseline_cache[algorithm] = {
                "ppl_threshold": self.ppl_threshold,
                "ppl_samples": self.ppl_samples,
                "ppl_baseline": self.ppl_baseline,
            }
        print_colored(
            f"[quality] ppl_threshold={self.ppl_threshold:.4f}",
            color_bg=Back.LIGHTYELLOW_EX,
        )

    def evaluate(self, candidate: str, prompt: str, context: Dict) -> ObjectiveScore:
        scored_text = truncate_prompt_from_text(candidate, prompt)
        ppl = self.calculator.analyze(scored_text)
        accepted = ppl <= self.ppl_threshold
        return ObjectiveScore(
            name=self.name,
            score=-ppl,
            accepted=accepted,
            details={
                "ppl": ppl,
                "threshold": self.ppl_threshold,
                "threshold_multiplier": float(self.cfg.get("threshold_multiplier", 1.0)),
                "prompt_truncated": True,
            },
        )


def build_ppl_calculator(cfg: Dict) -> PPLCalculator:
    model_name = cfg["model_name_or_path"]
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=cfg.get("device_map", "auto"),
        torch_dtype=resolve_torch_dtype(cfg.get("torch_dtype")),
    )
    model.eval()
    return PPLCalculator(model=model, tokenizer=tok)


def compute_global_ppl_threshold(
    prompts: List[str],
    watermark,
    ppl_calculator: PPLCalculator,
    baseline_cfg: Dict,
    default_dataset_cfg: Dict = None,
) -> Tuple[float, List[float], Dict]:
    source = normalize_baseline_source(baseline_cfg)
    pct = float(baseline_cfg.get("percentile", 75))

    if source == "natural_text":
        texts, dataset_cfg = load_quality_baseline_natural_texts(
            baseline_cfg=baseline_cfg,
            default_dataset_cfg=default_dataset_cfg,
        )
        ppl_values = compute_ppl_values(
            texts=texts,
            ppl_calculator=ppl_calculator,
            source=source,
        )
        metadata = {
            "source": source,
            "dataset": dataset_cfg,
            "sample_count": len(texts),
            "percentile": pct,
        }
    else:
        sample_count = int(baseline_cfg.get("samples", 100))
        if sample_count <= len(prompts):
            selected_prompts = prompts[:sample_count]
        else:
            selected_prompts = [random.choice(prompts) for _ in range(sample_count)]

        texts = []
        for prompt in selected_prompts:
            try:
                text = watermark.generate_unwatermarked_text(prompt)
            except Exception:
                text = watermark.generate_watermarked_text(prompt)
            texts.append(truncate_prompt_from_text(text, prompt))

        ppl_values = compute_ppl_values(
            texts=texts,
            ppl_calculator=ppl_calculator,
            source=source,
        )
        metadata = {
            "source": source,
            "sample_count": sample_count,
            "percentile": pct,
        }

    threshold = percentile(ppl_values, pct)
    metadata["threshold"] = threshold
    return threshold, ppl_values, metadata


def normalize_baseline_source(baseline_cfg: Dict) -> str:
    source = baseline_cfg.get("source", baseline_cfg.get("type", "generated_unwatermarked"))
    if source in {"global_unwatermarked", "generated_unwatermarked"}:
        return "generated_unwatermarked"
    if source in {"natural_text", "c4_natural_text"}:
        return "natural_text"
    raise ValueError(f"Unsupported quality baseline source: {source}")


def load_quality_baseline_natural_texts(
    baseline_cfg: Dict,
    default_dataset_cfg: Dict = None,
) -> Tuple[List[str], Dict]:
    dataset_cfg = dict(default_dataset_cfg or {})
    dataset_cfg.update(baseline_cfg.get("dataset", {}))
    if "path" not in dataset_cfg:
        raise ValueError(
            "quality.baseline.source='natural_text' requires baseline.dataset.path "
            "or a top-level dataset.path fallback."
        )
    if "num_samples" not in dataset_cfg and "samples" in baseline_cfg:
        dataset_cfg["num_samples"] = int(baseline_cfg["samples"])
    texts = load_natural_texts(dataset_cfg)
    if not texts:
        raise ValueError("quality natural_text baseline produced no texts.")
    return texts, dataset_cfg


def compute_ppl_values(
    texts: List[str],
    ppl_calculator: PPLCalculator,
    source: str,
) -> List[float]:
    ppl_values = []
    sample_count = len(texts)
    for idx, text in enumerate(texts, start=1):
        ppl = ppl_calculator.analyze(text)
        ppl_values.append(ppl)

        if idx % 10 == 0 or idx == sample_count:
            print_colored(
                f"[quality baseline] source={source} samples={idx}/{sample_count} "
                f"last_ppl={ppl:.4f}",
                color_bg=Back.LIGHTYELLOW_EX,
            )
    return ppl_values

