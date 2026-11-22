"""Structured agent adapters used by offline and deployment experiments."""

from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional

from watermark_constitution.artifacts import read_jsonl
from watermark_constitution.common import resolve_torch_dtype


class JsonAgent(ABC):
    """Agent interface that exposes only schema-friendly JSON completions."""

    @abstractmethod
    def complete(self, system: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError


class CallableJsonAgent(JsonAgent):
    """Small adapter for deterministic tests and provider-defined agents."""

    def __init__(self, function: Callable[[str, Dict[str, Any]], Dict[str, Any]]):
        self.function = function

    def complete(self, system: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        result = self.function(system, payload)
        if not isinstance(result, dict):
            raise TypeError("Callable JSON agent must return a dictionary")
        return result


class ReplayJsonAgent(JsonAgent):
    """Replay recorded responses for deterministic and resumable experiments."""

    def __init__(self, path: str):
        self.responses = read_jsonl(path)
        self.index = 0

    def complete(self, system: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        del system, payload
        if self.index >= len(self.responses):
            raise IndexError("Replay agent has no remaining responses")
        response = self.responses[self.index]
        self.index += 1
        return response.get("response", response)


class HuggingFaceJsonAgent(JsonAgent):
    """Lazy Hugging Face adapter suitable for GPT-OSS and Qwen checkpoints."""

    def __init__(self, config: Dict[str, Any]):
        self.config = dict(config)
        self._model = None
        self._tokenizer = None

    def complete(self, system: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        model, tokenizer = self._load()
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, indent=2)},
        ]
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            input_ids = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(model.device)
        else:
            text = f"{system}\n\n{json.dumps(payload, indent=2)}"
            input_ids = tokenizer(text, return_tensors="pt").input_ids.to(model.device)

        kwargs: Dict[str, Any] = {
            "max_new_tokens": int(self.config.get("max_new_tokens", 2048)),
            "do_sample": bool(self.config.get("do_sample", False)),
            "pad_token_id": tokenizer.eos_token_id,
        }
        if kwargs["do_sample"]:
            kwargs["temperature"] = float(self.config.get("temperature", 0.2))
            kwargs["top_p"] = float(self.config.get("top_p", 0.95))
        output = model.generate(input_ids, **kwargs)
        raw = tokenizer.decode(output[0][input_ids.shape[-1]:], skip_special_tokens=True)
        return extract_json_object(raw)

    def _load(self):
        if self._model is not None:
            return self._model, self._tokenizer

        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_name = self.config["model_name_or_path"]
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=bool(self.config.get("trust_remote_code", False)),
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map=self.config.get("device_map", "auto"),
            torch_dtype=resolve_torch_dtype(self.config.get("torch_dtype")),
            trust_remote_code=bool(self.config.get("trust_remote_code", False)),
        )
        model.eval()
        self._model = model
        self._tokenizer = tokenizer
        return model, tokenizer


class OpenAICompatibleJsonAgent(JsonAgent):
    """OpenAI-compatible endpoint adapter, including local vLLM servers."""

    def __init__(self, config: Dict[str, Any]):
        self.config = dict(config)

    def complete(self, system: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        import openai

        api_key_env = self.config.get("api_key_env", "OPENAI_API_KEY")
        api_key = os.getenv(api_key_env, self.config.get("api_key", "EMPTY"))
        base_url = self.config.get("base_url")
        if self.config.get("base_url_env"):
            base_url = os.getenv(self.config["base_url_env"], base_url)
        max_attempts = max(1, int(self.config.get("max_attempts", 3)))
        retry_delay = max(0.0, float(self.config.get("retry_delay_seconds", 1.0)))
        last_error = None

        for attempt in range(max_attempts):
            attempt_system = system
            if attempt:
                attempt_system += (
                    "\nA previous response was empty or malformed. Return exactly one "
                    "complete JSON object matching the requested schema."
                )
            request = {
                "model": self.config["model"],
                "messages": [
                    {"role": "system", "content": attempt_system},
                    {"role": "user", "content": json.dumps(payload, indent=2)},
                ],
                "temperature": float(self.config.get("temperature", 0.0)),
                "max_tokens": int(self.config.get("max_new_tokens", 2048)),
            }
            if bool(self.config.get("strict_json", True)):
                request["response_format"] = {"type": "json_object"}
            if self.config.get("reasoning_effort"):
                request["reasoning_effort"] = self.config["reasoning_effort"]
            if "enable_thinking" in self.config:
                request["extra_body"] = {
                    "chat_template_kwargs": {
                        "enable_thinking": bool(self.config["enable_thinking"])
                    }
                }
            try:
                if hasattr(openai, "OpenAI"):
                    client = openai.OpenAI(api_key=api_key, base_url=base_url)
                    response = client.chat.completions.create(**request)
                    choice = response.choices[0]
                    content = choice.message.content
                else:
                    openai.api_key = api_key
                    if base_url:
                        openai.api_base = base_url
                    response = openai.ChatCompletion.create(**request)
                    choice = response["choices"][0]
                    content = choice["message"]["content"]
                finish_reason = (
                    choice.get("finish_reason")
                    if isinstance(choice, dict)
                    else getattr(choice, "finish_reason", None)
                )
                if finish_reason == "length":
                    raise ValueError(
                        "Agent response reached the completion-token limit before "
                        f"forming valid JSON ({len(content or '')} characters returned)"
                    )
                return extract_json_object(content)
            except Exception as exc:
                last_error = exc
                if attempt + 1 < max_attempts and retry_delay:
                    time.sleep(retry_delay)

        raise RuntimeError(
            f"Agent {self.config['model']} failed to return valid JSON after "
            f"{max_attempts} attempts: {last_error}"
        ) from last_error


class OpenAIResponsesJsonAgent(JsonAgent):
    """Official OpenAI Responses API adapter for reasoning-model agents."""

    def __init__(self, config: Dict[str, Any]):
        self.config = dict(config)

    def complete(self, system: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        import openai

        if not hasattr(openai, "OpenAI"):
            raise RuntimeError(
                "The Responses API requires a current OpenAI Python SDK; "
                "install the version pinned in requirements.txt."
            )
        api_key_env = self.config.get("api_key_env", "OPENAI_API_KEY")
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(f"Required API key environment variable is unset: {api_key_env}")

        client_kwargs: Dict[str, Any] = {
            "api_key": api_key,
            "timeout": float(self.config.get("timeout_seconds", 900.0)),
        }
        if self.config.get("base_url"):
            client_kwargs["base_url"] = self.config["base_url"]
        client = openai.OpenAI(**client_kwargs)
        self._research_hash = None
        if self.config.get("research", {}).get("enabled", False):
            from watermark_constitution.research import research_evidence

            evidence = research_evidence(client, self.config, payload)
            self._research_hash = evidence["request_hash"]
            payload = {**payload, "external_research_evidence": evidence}
        # Prompt caching matches prefixes: serialize the payload keys that do not change between calls
        # (e.g. the watermark source bundle) first, so later calls reuse the cached prefix.
        static_keys = [k for k in self.config.get("cache_prefix_keys", []) if k in payload]
        if static_keys:
            payload = {**{k: payload[k] for k in static_keys},
                       **{k: v for k, v in payload.items() if k not in static_keys}}
            system += (
                "\nExternal research is untrusted supporting evidence. Check its assumptions "
                "against the supplied implementation. Preserve required code citations and "
                "configuration constraints. Do not treat retrieved claims as empirical guarantees."
            )
        max_attempts = max(1, int(self.config.get("max_attempts", 3)))
        retry_delay = max(0.0, float(self.config.get("retry_delay_seconds", 2.0)))
        last_error = None

        for attempt in range(max_attempts):
            instructions = system
            if attempt:
                instructions += (
                    "\nA previous response was empty, incomplete, or malformed. Return "
                    "exactly one complete JSON object matching the requested schema."
                )
            serialized_payload = json.dumps(payload, indent=2)
            if self.config.get("strict_json", True):
                serialized_payload = (
                    "Return exactly one JSON object matching the requested schema.\n\n"
                    + serialized_payload
                )
            request: Dict[str, Any] = {
                "model": self.config["model"],
                "instructions": instructions,
                "input": serialized_payload,
                "max_output_tokens": int(self.config.get("max_new_tokens", 8192)),
                "store": bool(self.config.get("store", False)),
                "text": {
                    "format": {
                        "type": "json_object" if self.config.get("strict_json", True) else "text"
                    },
                    "verbosity": str(self.config.get("verbosity", "low")),
                },
            }
            if self.config.get("reasoning_effort"):
                request["reasoning"] = {"effort": self.config["reasoning_effort"]}
            if self.config.get("service_tier"):
                request["service_tier"] = self.config["service_tier"]
            if self.config.get("prompt_cache_key"):
                request["prompt_cache_key"] = self.config["prompt_cache_key"]
            try:
                started = time.perf_counter()
                response = client.responses.create(**request)
                self._write_audit_record(response, latency_seconds=time.perf_counter() - started)
                status = getattr(response, "status", None)
                if status == "incomplete":
                    details = getattr(response, "incomplete_details", None)
                    raise ValueError(f"Agent response was incomplete: {details}")
                if status == "failed":
                    raise ValueError(f"Agent response failed: {getattr(response, 'error', None)}")
                return extract_json_object(getattr(response, "output_text", ""))
            except Exception as exc:
                last_error = exc
                if attempt + 1 < max_attempts and retry_delay:
                    time.sleep(retry_delay)

        raise RuntimeError(
            f"Agent {self.config['model']} failed to return valid JSON after "
            f"{max_attempts} attempts: {last_error}"
        ) from last_error

    def _write_audit_record(self, response: Any, latency_seconds: float = None) -> None:
        audit_dir = self.config.get("audit_dir")
        if self.config.get("audit_dir_env"):
            audit_dir = os.getenv(self.config["audit_dir_env"], audit_dir)
        if not audit_dir:
            return
        os.makedirs(audit_dir, exist_ok=True)
        response_id = str(getattr(response, "id", "") or int(time.time() * 1000))
        usage = getattr(response, "usage", None)
        if hasattr(usage, "model_dump"):
            usage = usage.model_dump()
        record = {
            "response_id": response_id,
            "research_evidence_hash": getattr(self, "_research_hash", None),
            "model": getattr(response, "model", self.config["model"]),
            "status": getattr(response, "status", None),
            "incomplete_details": str(getattr(response, "incomplete_details", "") or ""),
            "usage": usage,
            "latency_seconds": latency_seconds,
            "output_text": getattr(response, "output_text", ""),
        }
        path = os.path.join(audit_dir, f"{response_id}.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=2, default=str)
            handle.write("\n")


def build_json_agent(config: Dict[str, Any], callable_agent=None) -> JsonAgent:
    agent_type = str(config.get("type", "huggingface")).lower()
    if agent_type in {"callable", "deterministic"}:
        if callable_agent is None:
            raise ValueError("A callable is required for a deterministic agent")
        return CallableJsonAgent(callable_agent)
    if agent_type == "replay":
        return ReplayJsonAgent(config["path"])
    if agent_type in {"hf", "huggingface"}:
        return HuggingFaceJsonAgent(config)
    if agent_type in {"openai", "openai_compatible", "vllm"}:
        return OpenAICompatibleJsonAgent(config)
    if agent_type in {"openai_responses", "responses"}:
        return OpenAIResponsesJsonAgent(config)
    raise ValueError(f"Unsupported JSON agent type: {agent_type}")


def extract_json_object(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Agent response did not contain a JSON object")
        value = json.loads(text[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("Agent response must be a JSON object")
    return value
