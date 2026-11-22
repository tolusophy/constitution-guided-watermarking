"""Shared objective interfaces."""

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class ObjectiveScore:
    name: str
    score: float
    accepted: bool
    details: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "score": self.score,
            "accepted": self.accepted,
            **self.details,
        }


class Objective:
    name = "objective"

    def prepare(self, context: Dict) -> None:
        pass

    def evaluate(self, candidate: str, prompt: str, context: Dict) -> ObjectiveScore:
        raise NotImplementedError

