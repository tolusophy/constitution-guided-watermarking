"""Load the frozen serving model and its MarkLLM generation configuration."""

from typing import Dict

from transformers import AutoModelForCausalLM, AutoTokenizer

from utils.transformers_config import TransformersConfig
from watermark_constitution.common import resolve_torch_dtype

_GENERATOR_CACHE = {}


def build_generator(cfg: Dict):
    model_name = cfg["model_name_or_path"]
    cache_key = (
        model_name,
        str(cfg.get("device_map", "auto")),
        str(cfg.get("torch_dtype")),
        int(cfg.get("max_new_tokens", 200)),
        int(cfg.get("min_length", 0)),
        bool(cfg.get("do_sample", True)),
        int(cfg.get("no_repeat_ngram_size", 4)),
    )
    if cfg.get("reuse_loaded_model", False) and cache_key in _GENERATOR_CACHE:
        return _GENERATOR_CACHE[cache_key]
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=cfg.get("device_map", "auto"),
        torch_dtype=resolve_torch_dtype(cfg.get("torch_dtype")),
    )
    model.eval()

    primary_device = next(model.parameters()).device
    transformers_config = TransformersConfig(
        model=model,
        tokenizer=tok,
        vocab_size=model.config.vocab_size,
        device=str(primary_device),
        max_new_tokens=cfg.get("max_new_tokens", 200),
        min_length=cfg.get("min_length", 0),
        do_sample=cfg.get("do_sample", True),
        no_repeat_ngram_size=cfg.get("no_repeat_ngram_size", 4),
    )
    result = (model, tok, transformers_config)
    if cfg.get("reuse_loaded_model", False):
        _GENERATOR_CACHE[cache_key] = result
    return result
