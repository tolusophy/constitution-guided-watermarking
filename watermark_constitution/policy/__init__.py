"""Policy compilation, routing, variants, and reference evaluation."""

__all__ = [
    "compile_policy_modes",
    "create_hyperparameter_variants",
    "evaluate_policy_grid",
    "route_prompt",
]


def __getattr__(name):
    if name == "compile_policy_modes":
        from watermark_constitution.policy.compiler import compile_policy_modes

        return compile_policy_modes
    if name == "evaluate_policy_grid":
        from watermark_constitution.policy.evaluator import evaluate_policy_grid

        return evaluate_policy_grid
    if name == "route_prompt":
        from watermark_constitution.policy.router import route_prompt

        return route_prompt
    if name == "create_hyperparameter_variants":
        from watermark_constitution.policy.variants import create_hyperparameter_variants

        return create_hyperparameter_variants
    raise AttributeError(name)
