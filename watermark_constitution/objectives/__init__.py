"""Constitution objective implementations."""

__all__ = ["QualityObjective", "RobustnessObjective"]


def __getattr__(name):
    if name == "QualityObjective":
        from watermark_constitution.objectives.quality import QualityObjective

        return QualityObjective
    if name == "RobustnessObjective":
        from watermark_constitution.objectives.robustness import RobustnessObjective

        return RobustnessObjective
    raise AttributeError(name)
