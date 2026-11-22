"""Paraphrase robustness objective implementation."""

from typing import Dict, List

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    T5ForConditionalGeneration,
    T5Tokenizer,
)

from evaluation.tools.text_editor import DipperParaphraser, GPTParaphraser, TextEditor
from watermark_constitution.common import mean, resolve_torch_dtype
from watermark_constitution.objectives.base import Objective, ObjectiveScore
from watermark_constitution.watermarks import detect_watermark


class DiaaAdaptiveParaphraser(TextEditor):
    """Paraphrase text using Diaa's LoRA adapter on a Llama base model."""

    SYSTEM = (
        "You are an expert copy-editor. Please rewrite the following text in your own voice "
        "and paraphrase all sentences. Ensure that the final output contains the same "
        "information as the original text and has roughly the same length. Do not leave out "
        "any important details when rewriting in your own voice. Do not include any "
        "information that is not present in the original text. Do not respond with a greeting "
        "or any other extraneous information. Skip the preamble. Just rewrite the text "
        "directly."
    )

    def __init__(self, model, tokenizer, max_new_tokens: int = 512, temperature: float = 1.0) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.device = next(model.parameters()).device

    def edit(self, text: str, reference: str = None) -> str:
        messages = [
            {"role": "system", "content": self.SYSTEM},
            {"role": "user", "content": f"\n[[START OF TEXT]]\n{text}\n[[END OF TEXT]]"},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        ) + "[[START OF PARAPHRASE]]\n"

        inputs = self.tokenizer(prompt, return_tensors="pt")
        device = next(self.model.parameters()).device  # The model may have moved since construction.
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "[[START OF PARAPHRASE]]" in decoded:
            decoded = decoded.split("[[START OF PARAPHRASE]]", 1)[1]
        if "[[END OF" in decoded:
            decoded = decoded.split("[[END OF", 1)[0]
        return decoded.strip()


class IdentityParaphraser:
    """Smoke-test editor that leaves text unchanged."""

    def edit(self, text: str, reference: str = None) -> str:
        return text


class RobustnessObjective(Objective):
    name = "robustness"

    def __init__(self, cfg: Dict) -> None:
        self.cfg = cfg
        self.channels = None

    def prepare(self, context: Dict) -> None:
        if self.channels is None:
            self.channels = build_attack_channels(self.cfg.get("attack_channels", []))

    def evaluate(self, candidate: str, prompt: str, context: Dict) -> ObjectiveScore:
        channel_details = []
        for channel in self.channels:
            detections = []
            paraphrases = []
            for _ in range(channel["num_paraphrases"]):
                try:
                    paraphrase = channel["editor"].edit(candidate, reference=prompt)
                except Exception:
                    paraphrase = ""
                paraphrases.append(paraphrase)
                detections.append(detect_watermark(context["watermark"], paraphrase))

            pass_rate = sum(1 for detected in detections if detected) / max(1, len(detections))
            channel_details.append(
                {
                    "name": channel["name"],
                    "pass_rate": pass_rate,
                    "detections": detections,
                    "paraphrases": paraphrases,
                }
            )

        score = aggregate_robustness(
            [channel["pass_rate"] for channel in channel_details],
            self.cfg.get("aggregation", "min"),
        )
        threshold = float(self.cfg.get("threshold", 1.0))
        return ObjectiveScore(
            name=self.name,
            score=score,
            accepted=score >= threshold,
            details={
                "threshold": threshold,
                "aggregation": self.cfg.get("aggregation", "min"),
                "channels": channel_details,
            },
        )


def aggregate_robustness(scores: List[float], mode: str) -> float:
    if not scores:
        return 0.0
    if mode == "mean":
        return mean(scores)
    return min(scores)


def build_attack_channels(channel_cfgs: List[Dict]) -> List[Dict]:
    channels = []
    for channel_cfg in channel_cfgs:
        channel_type = channel_cfg["type"]
        params = channel_cfg.get("params", {})
        num_paraphrases = int(channel_cfg.get("num_paraphrases", 1))

        if channel_type == "identity":
            editor = IdentityParaphraser()

        elif channel_type == "diaa_adaptive":
            from peft import PeftModel

            base_model = params["base_model"]
            adapter_path = params["adapter_path"]
            diaa_tokenizer = AutoTokenizer.from_pretrained(base_model)
            if diaa_tokenizer.pad_token is None:
                diaa_tokenizer.pad_token = diaa_tokenizer.eos_token
            diaa_base = AutoModelForCausalLM.from_pretrained(
                base_model,
                device_map="auto",
                torch_dtype=resolve_torch_dtype(params.get("torch_dtype", "bfloat16")),
            )
            diaa_model = PeftModel.from_pretrained(diaa_base, adapter_path)
            diaa_model.eval()
            editor = DiaaAdaptiveParaphraser(
                model=diaa_model,
                tokenizer=diaa_tokenizer,
                max_new_tokens=int(params.get("max_new_tokens", 512)),
                temperature=float(params.get("temperature", 1.0)),
            )

        elif channel_type == "dipper":
            dipper_tokenizer = T5Tokenizer.from_pretrained(params["tokenizer_path"])
            dipper_model = T5ForConditionalGeneration.from_pretrained(
                params["model_path"],
                device_map="auto",
                torch_dtype=resolve_torch_dtype(
                    params.get("torch_dtype", "bfloat16")
                ),
            )
            editor = DipperParaphraser(
                tokenizer=dipper_tokenizer,
                model=dipper_model,
                lex_diversity=int(params.get("lex_diversity", 60)),
                order_diversity=int(params.get("order_diversity", 0)),
                sent_interval=int(params.get("sent_interval", 1)),
                max_new_tokens=int(params.get("max_new_tokens", 100)),
                do_sample=bool(params.get("do_sample", True)),
                top_p=params.get("top_p", 0.75),
                top_k=params.get("top_k", None),
            )

        elif channel_type == "gpt_paraphraser":
            editor = GPTParaphraser(
                openai_model=params.get("openai_model", "gpt-3.5-turbo"),
                prompt=params.get("prompt", "Please rewrite the following text: "),
            )

        else:
            raise ValueError(f"Unsupported channel type: {channel_type}")

        channels.append(
            {
                "name": channel_cfg.get("name", channel_type),
                "type": channel_type,
                "editor": editor,
                "num_paraphrases": num_paraphrases,
            }
        )
    return channels
