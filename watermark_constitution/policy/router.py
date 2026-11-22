"""Prompt-to-policy routing helpers."""

from typing import Dict, List


def route_prompt(prompt: str, modes: List[Dict], routing_cfg: Dict = None) -> Dict:
    """Route a prompt to a policy mode using provider-specified keyword rules."""
    routing_cfg = routing_cfg or {}
    rules = routing_cfg.get("rules", [])
    prompt_l = (prompt or "").lower()
    mode_by_name = {mode["name"]: mode for mode in modes}

    for rule in rules:
        keywords = [item.lower() for item in rule.get("keywords", [])]
        if any(keyword in prompt_l for keyword in keywords):
            mode = mode_by_name.get(rule["mode"])
            if mode is not None:
                return {"mode": mode, "reason": f"matched rule {rule.get('name', rule['mode'])}"}

    default_name = routing_cfg.get("default_mode")
    if default_name and default_name in mode_by_name:
        return {"mode": mode_by_name[default_name], "reason": "default mode"}
    if modes:
        return {"mode": modes[0], "reason": "first mode fallback"}
    return {"mode": None, "reason": "no modes configured"}
