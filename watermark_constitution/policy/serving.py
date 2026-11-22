"""Reasoning-model serving with watermarking restricted to visible answers."""

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence

import torch
from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList


DEFAULT_REASONING_END = "</think>"


@dataclass
class ReasoningGenerationResult:
    """Structured serving output used by policy evaluation."""

    reasoning: Optional[str]
    answer: str
    full_generated_text: str
    boundary_found: bool
    watermark_applied: bool
    total_generated_tokens: int
    reasoning_tokens: int
    answer_tokens: int
    answer_limit_reached: bool

    def to_dict(self) -> Dict:
        return asdict(self)


class MissingReasoningBoundaryError(RuntimeError):
    """Raised when answer-only watermarking cannot find the answer boundary."""


def find_subsequence_end(sequence: Sequence[int], subsequence: Sequence[int]) -> Optional[int]:
    """Return the exclusive end index of the first matching subsequence."""
    if not subsequence or len(sequence) < len(subsequence):
        return None
    width = len(subsequence)
    target = list(subsequence)
    for start in range(len(sequence) - width + 1):
        if list(sequence[start:start + width]) == target:
            return start + width
    return None


def answer_token_ids(
    sequence: torch.LongTensor,
    generation_start_index: int,
    boundary_token_ids: Sequence[int],
) -> Optional[torch.LongTensor]:
    """Extract answer tokens after a generated reasoning boundary."""
    generated = sequence[generation_start_index:]
    boundary_end = find_subsequence_end(generated.tolist(), boundary_token_ids)
    if boundary_end is None:
        return None
    return generated[boundary_end:]


class AnswerOnlyWatermarkLogitsProcessor(LogitsProcessor):
    """Apply a watermark processor only after the reasoning end marker.

    The delegated processor receives only answer-local history. This resets the
    watermark context at the public response boundary and keeps hidden reasoning
    independent of the watermark configuration.
    """

    def __init__(
        self,
        delegate: LogitsProcessor,
        boundary_token_ids: Sequence[int],
        generation_start_index: int,
    ) -> None:
        if not boundary_token_ids:
            raise ValueError("boundary_token_ids must not be empty")
        self.delegate = delegate
        self.boundary_token_ids = list(boundary_token_ids)
        self.generation_start_index = int(generation_start_index)

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        for batch_index in range(input_ids.shape[0]):
            local_answer_ids = answer_token_ids(
                input_ids[batch_index],
                self.generation_start_index,
                self.boundary_token_ids,
            )
            if local_answer_ids is None:
                continue
            scores[batch_index:batch_index + 1] = self.delegate(
                local_answer_ids.unsqueeze(0),
                scores[batch_index:batch_index + 1],
            )
        return scores


class AnswerTokenLimitStoppingCriteria(StoppingCriteria):
    """Stop once every active sequence has produced the answer-token budget."""

    def __init__(
        self,
        boundary_token_ids: Sequence[int],
        generation_start_index: int,
        max_answer_tokens: int,
    ) -> None:
        if max_answer_tokens < 1:
            raise ValueError("max_answer_tokens must be positive")
        self.boundary_token_ids = list(boundary_token_ids)
        self.generation_start_index = int(generation_start_index)
        self.max_answer_tokens = int(max_answer_tokens)

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        answer_lengths = []
        for sequence in input_ids:
            local_answer_ids = answer_token_ids(
                sequence,
                self.generation_start_index,
                self.boundary_token_ids,
            )
            if local_answer_ids is None:
                return False
            answer_lengths.append(local_answer_ids.shape[-1])
        return bool(answer_lengths) and all(
            length >= self.max_answer_tokens for length in answer_lengths
        )


def generate_reasoning_response(
    watermark,
    prompt: str,
    generator_cfg: Dict,
    watermarked: bool = True,
) -> Dict:
    """Generate one reasoning response and expose only the final answer.

    This path intentionally supports batch size one. Prompt-level watermark
    decisions can therefore use different configurations without mixing state.
    """
    reasoning_cfg = generator_cfg.get("reasoning", {})
    model = watermark.config.generation_model
    tokenizer = watermark.config.generation_tokenizer
    boundary_text = reasoning_cfg.get("end_marker", DEFAULT_REASONING_END)
    boundary_ids = tokenizer.encode(boundary_text, add_special_tokens=False)
    if not boundary_ids:
        raise ValueError(f"Tokenizer produced no IDs for reasoning boundary {boundary_text!r}")

    messages = [{"role": "user", "content": prompt}]
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("Reasoning serving requires a tokenizer chat template")
    rendered_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=bool(reasoning_cfg.get("enable_thinking", True)),
    )
    encoded = tokenizer(rendered_prompt, return_tensors="pt", add_special_tokens=False)
    device = next(model.parameters()).device
    encoded = {name: value.to(device) for name, value in encoded.items()}
    generation_start = encoded["input_ids"].shape[-1]

    logits_processors = LogitsProcessorList()
    if watermarked:
        logits_processors.append(
            AnswerOnlyWatermarkLogitsProcessor(
                delegate=watermark.logits_processor,
                boundary_token_ids=boundary_ids,
                generation_start_index=generation_start,
            )
        )

    max_answer_tokens = int(reasoning_cfg.get("max_answer_tokens", 512))
    stopping_criteria = StoppingCriteriaList([
        AnswerTokenLimitStoppingCriteria(
            boundary_token_ids=boundary_ids,
            generation_start_index=generation_start,
            max_answer_tokens=max_answer_tokens,
        )
    ])
    generation_kwargs = reasoning_generation_kwargs(generator_cfg, tokenizer)
    output = model.generate(
        **encoded,
        logits_processor=logits_processors,
        stopping_criteria=stopping_criteria,
        **generation_kwargs,
    )
    sequences = output.sequences if hasattr(output, "sequences") else output
    generated_ids = sequences[0, generation_start:]
    result = split_reasoning_generation(
        tokenizer=tokenizer,
        generated_ids=generated_ids,
        boundary_token_ids=boundary_ids,
        watermarked=watermarked,
        max_answer_tokens=max_answer_tokens,
        store_reasoning=bool(reasoning_cfg.get("store_reasoning", True)),
    )
    if reasoning_cfg.get("require_boundary", True) and not result.boundary_found:
        raise MissingReasoningBoundaryError(
            "The model exhausted its generation budget before producing </think>."
        )
    return result.to_dict()


def reasoning_generation_kwargs(generator_cfg: Dict, tokenizer) -> Dict:
    reasoning_cfg = generator_cfg.get("reasoning", {})
    do_sample = bool(reasoning_cfg.get("do_sample", generator_cfg.get("do_sample", True)))
    kwargs = {
        "max_new_tokens": int(reasoning_cfg.get("max_total_new_tokens", 4096)),
        "do_sample": do_sample,
        "return_dict_in_generate": True,
        "pad_token_id": (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        ),
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        for name, default in (("temperature", 0.6), ("top_p", 0.95), ("top_k", 20)):
            value = reasoning_cfg.get(name, default)
            if value is not None:
                kwargs[name] = value
        if reasoning_cfg.get("min_p") is not None:
            kwargs["min_p"] = reasoning_cfg["min_p"]
    no_repeat = int(generator_cfg.get("no_repeat_ngram_size", 0))
    if no_repeat > 0:
        kwargs["no_repeat_ngram_size"] = no_repeat
    return kwargs


def split_reasoning_generation(
    tokenizer,
    generated_ids: torch.LongTensor,
    boundary_token_ids: Sequence[int],
    watermarked: bool,
    max_answer_tokens: int,
    store_reasoning: bool,
) -> ReasoningGenerationResult:
    token_list: List[int] = generated_ids.tolist()
    boundary_end = find_subsequence_end(token_list, boundary_token_ids)
    full_text = decode_tokens(tokenizer, generated_ids, skip_special_tokens=False)
    if boundary_end is None:
        return ReasoningGenerationResult(
            reasoning=clean_reasoning_text(full_text) if store_reasoning else None,
            answer="",
            full_generated_text=full_text,
            boundary_found=False,
            watermark_applied=False,
            total_generated_tokens=len(token_list),
            reasoning_tokens=len(token_list),
            answer_tokens=0,
            answer_limit_reached=False,
        )

    reasoning_ids = generated_ids[:boundary_end - len(boundary_token_ids)]
    visible_ids = generated_ids[boundary_end:]
    reasoning_text = decode_tokens(tokenizer, reasoning_ids, skip_special_tokens=True)
    # Preserve leading whitespace so detector tokenization matches generation.
    answer = decode_tokens(tokenizer, visible_ids, skip_special_tokens=True)
    return ReasoningGenerationResult(
        reasoning=clean_reasoning_text(reasoning_text) if store_reasoning else None,
        answer=answer,
        full_generated_text=full_text,
        boundary_found=True,
        watermark_applied=bool(watermarked and visible_ids.numel() > 0),
        total_generated_tokens=len(token_list),
        reasoning_tokens=int(reasoning_ids.numel()),
        answer_tokens=int(visible_ids.numel()),
        answer_limit_reached=int(visible_ids.numel()) >= max_answer_tokens,
    )


def clean_reasoning_text(text: str) -> str:
    text = text.strip()
    if text.startswith("<think>"):
        text = text[len("<think>"):].lstrip()
    return text


def decode_tokens(tokenizer, token_ids, skip_special_tokens: bool) -> str:
    try:
        return tokenizer.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=False,
        )
    except TypeError:
        return tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)


def generate_chat_response(
    watermark,
    prompt: str,
    generator_cfg: Dict,
    watermarked: bool = True,
) -> Dict:
    """Generate one answer from a non-reasoning chat model (chat template, no thinking).

    The watermark processor sees the full history, as in MarkLLM generation; detection
    scores only the visible answer. Stateful processors (SynthID) are reset per answer so
    one answer's watermark does not depend on the previous generation.
    """
    chat_cfg = generator_cfg.get("chat", {})
    model = watermark.config.generation_model
    tokenizer = watermark.config.generation_tokenizer
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("Chat serving requires a tokenizer chat template")
    # enable_thinking only affects templates that read it (Qwen3); others render identically.
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
        enable_thinking=bool(chat_cfg.get("enable_thinking", False)))
    encoded = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
    device = next(model.parameters()).device
    encoded = {name: value.to(device) for name, value in encoded.items()}
    start = encoded["input_ids"].shape[-1]
    processors = LogitsProcessorList()
    if watermarked:
        if hasattr(watermark.logits_processor, "state"):
            watermark.logits_processor.state = None
        processors.append(watermark.logits_processor)
    max_answer_tokens = int(chat_cfg.get("max_answer_tokens", 512))
    kwargs = {
        "max_new_tokens": max_answer_tokens,
        "do_sample": bool(chat_cfg.get("do_sample", True)),
        "return_dict_in_generate": True,
        "pad_token_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if kwargs["do_sample"]:
        for name, default in (("temperature", 0.6), ("top_p", 0.95), ("top_k", 20)):
            if chat_cfg.get(name, default) is not None:
                kwargs[name] = chat_cfg.get(name, default)
    output = model.generate(**encoded, logits_processor=processors, **kwargs)
    sequences = output.sequences if hasattr(output, "sequences") else output
    answer_ids = sequences[0, start:]
    if tokenizer.eos_token_id is not None:
        eos = (answer_ids == tokenizer.eos_token_id).nonzero()
        if len(eos):
            answer_ids = answer_ids[: int(eos[0])]
    answer = tokenizer.decode(answer_ids, skip_special_tokens=True)
    return {
        "reasoning": None, "answer": answer, "full_generated_text": answer, "boundary_found": True,
        "watermark_applied": bool(watermarked), "total_generated_tokens": int(answer_ids.shape[-1]),
        "reasoning_tokens": 0, "answer_tokens": int(answer_ids.shape[-1]),
        "answer_limit_reached": int(answer_ids.shape[-1]) >= max_answer_tokens, "answer_only": True,
    }
