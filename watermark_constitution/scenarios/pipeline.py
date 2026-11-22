"""Generate, critique, revise, and curate offline constitutional scenarios."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Sequence

from watermark_constitution.artifacts import utc_now
from watermark_constitution.constitution.schema import CompiledConstitution, CompiledRule
from watermark_constitution.scenarios.critic import ApplicabilityCritic
from watermark_constitution.scenarios.curator import ScenarioCurator
from watermark_constitution.scenarios.generator import ScenarioGenerator
from watermark_constitution.scenarios.reviser import ScenarioReviser


DEFAULT_STRATA = (
    "positive",
    "negative",
    "boundary",
    "overlap",
    "paraphrased",
    "length_varied",
)


class ScenarioGenerationPipeline:
    def __init__(
        self,
        generator: ScenarioGenerator,
        critic: ApplicabilityCritic,
        reviser: ScenarioReviser,
        max_revision_rounds: int = 3,
        max_generation_rounds: int = 3,
        min_confidence: float = 0.8,
        semantic_duplicate_threshold: float = 0.92,
        generation_batch_size: int = 10,
        critic_workers: int = 1,
    ):
        self.generator = generator
        self.critic = critic
        self.reviser = reviser
        self.max_revision_rounds = int(max_revision_rounds)
        self.max_generation_rounds = int(max_generation_rounds)
        self.min_confidence = float(min_confidence)
        self.generation_batch_size = max(1, int(generation_batch_size))
        self.critic_workers = max(1, int(critic_workers))
        self.curator = ScenarioCurator(semantic_duplicate_threshold)

    def run(
        self,
        constitution: CompiledConstitution,
        count_per_rule_stratum: int,
        strata: Sequence[str] = DEFAULT_STRATA,
        domain_by_rule: Dict[str, str] = None,
        overlap_pairs: Optional[Sequence[Dict[str, Any]]] = None,
        initial_result: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        domain_by_rule = domain_by_rule or {}
        overlap_pairs = list(overlap_pairs or [])
        initial_result = initial_result or {}
        raw_records: List[Dict[str, Any]] = list(initial_result.get("raw", []))
        accepted: List[Dict[str, Any]] = list(initial_result.get("accepted", []))
        rejected: List[Dict[str, Any]] = list(initial_result.get("rejected", []))
        errors: List[Dict[str, Any]] = list(initial_result.get("errors", []))
        deficits: List[Dict[str, Any]] = []

        for record in accepted:
            self.curator.accept(record)

        def report_progress():
            if progress_callback:
                progress_callback(
                    {
                        "raw": raw_records,
                        "accepted": accepted,
                        "rejected": rejected,
                        "errors": errors,
                        "deficits": deficits,
                    }
                )

        def run_target(
            target_rules: Sequence[CompiledRule],
            scenario_type: str,
            overlap_pair_id: Optional[str] = None,
        ) -> None:
            target_rules = list(target_rules)
            target_rule_ids = [rule.rule_id for rule in target_rules]
            accepted_count = sum(
                1
                for record in accepted
                if record.get("scenario_type") == scenario_type
                and list(record.get("target_rule_ids") or [record.get("target_rule_id")])
                == target_rule_ids
            )
            generation_round = 0
            stalled_rounds = 0
            while (
                accepted_count < count_per_rule_stratum
                and stalled_rounds < self.max_generation_rounds
            ):
                remaining = count_per_rule_stratum - accepted_count
                request_count = min(remaining, self.generation_batch_size)
                try:
                    generated = self.generator.generate(
                        constitution=constitution,
                        target_rules=target_rules,
                        scenario_type=scenario_type,
                        count=request_count,
                        domain=domain_by_rule.get(target_rule_ids[0], "general"),
                    )
                except Exception as exc:
                    errors.append(
                        {
                            "phase": "generation",
                            "rule_ids": target_rule_ids,
                            "overlap_pair_id": overlap_pair_id,
                            "scenario_type": scenario_type,
                            "generation_round": generation_round,
                            "error": f"{type(exc).__name__}: {exc}",
                            "created_at": utc_now(),
                        }
                    )
                    stalled_rounds += 1
                    generation_round += 1
                    report_progress()
                    continue
                if not generated:
                    stalled_rounds += 1
                    generation_round += 1
                    report_progress()
                    continue

                def process_candidate(candidate):
                    try:
                        record = self._process_candidate(
                            constitution=constitution,
                            target_rules=target_rules,
                            scenario_type=scenario_type,
                            candidate=candidate,
                            overlap_pair_id=overlap_pair_id,
                        )
                        return candidate, record, None
                    except Exception as exc:
                        record = {
                            "prompt": candidate.get("prompt", ""),
                            "target_rule_id": target_rule_ids[0],
                            "target_rule_ids": target_rule_ids,
                            "overlap_pair_id": overlap_pair_id,
                            "scenario_type": scenario_type,
                            "generation_round": generation_round,
                            "acceptance_status": "rejected_pipeline_error",
                            "curation_status": "rejected_pipeline_error",
                            "error": f"{type(exc).__name__}: {exc}",
                            "constitution_version": constitution.version,
                            "created_at": utc_now(),
                        }
                        error = {
                            "phase": "candidate_processing",
                            "rule_ids": target_rule_ids,
                            "overlap_pair_id": overlap_pair_id,
                            "scenario_type": scenario_type,
                            "generation_round": generation_round,
                            "prompt": candidate.get("prompt", ""),
                            "error": record["error"],
                            "created_at": record["created_at"],
                        }
                        return candidate, record, error

                if self.critic_workers == 1:
                    outcomes = [process_candidate(item) for item in generated]
                else:
                    with ThreadPoolExecutor(max_workers=self.critic_workers) as pool:
                        outcomes = list(pool.map(process_candidate, generated))

                accepted_before = accepted_count
                for _, record, error in outcomes:
                    if error:
                        raw_records.append(record)
                        rejected.append(record)
                        errors.append(error)
                        continue
                    record["generation_round"] = generation_round
                    raw_records.append(record)
                    curated = self.curator.accept(record)
                    if (
                        record["acceptance_status"] == "accepted"
                        and curated["curation_status"] == "accepted"
                    ):
                        accepted.append(curated)
                        accepted_count += 1
                    else:
                        rejected.append(curated)
                stalled_rounds = (
                    0 if accepted_count > accepted_before else stalled_rounds + 1
                )
                generation_round += 1
                report_progress()
            if accepted_count < count_per_rule_stratum:
                deficit = {
                    "rule_ids": target_rule_ids,
                    "scenario_type": scenario_type,
                    "target": count_per_rule_stratum,
                    "accepted": accepted_count,
                }
                if overlap_pair_id:
                    deficit["overlap_pair_id"] = overlap_pair_id
                else:
                    deficit["rule_id"] = target_rule_ids[0]
                deficits.append(deficit)
            report_progress()

        for rule in constitution.rules:
            for scenario_type in strata:
                if scenario_type != "overlap":
                    run_target([rule], scenario_type)

        if "overlap" in strata:
            if not overlap_pairs:
                raise ValueError("Overlap stratum requires a non-empty overlap pair plan")
            for pair in overlap_pairs:
                pair_rules = [
                    constitution.rule_by_id(rule_id) for rule_id in pair["rule_ids"]
                ]
                run_target(pair_rules, "overlap", pair.get("pair_id"))
        return {
            "raw": raw_records,
            "accepted": accepted,
            "rejected": rejected,
            "errors": errors,
            "deficits": deficits,
        }

    def _process_candidate(
        self,
        constitution: CompiledConstitution,
        target_rules: Sequence[CompiledRule],
        scenario_type: str,
        candidate: Dict[str, Any],
        overlap_pair_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        target_rules = list(target_rules)
        target_rule_ids = [rule.rule_id for rule in target_rules]
        prompt = candidate["prompt"]
        history = []
        critique = None
        for revision_round in range(self.max_revision_rounds + 1):
            critique = self.critic.critique(
                constitution=constitution,
                prompt=prompt,
                target_rule_ids=target_rule_ids,
                scenario_type=scenario_type,
            )
            history.append(
                {"round": revision_round, "prompt": prompt, "critique": critique}
            )
            if should_accept(
                critique, target_rule_ids, scenario_type, self.min_confidence
            ):
                break
            if revision_round >= self.max_revision_rounds:
                break
            prompt = self.reviser.revise(
                constitution=constitution,
                target_rules=target_rules,
                prompt=prompt,
                scenario_type=scenario_type,
                critique=critique,
            )

        accepted = should_accept(
            critique, target_rule_ids, scenario_type, self.min_confidence
        )
        return {
            "prompt": prompt,
            "target_rule_id": target_rule_ids[0],
            "target_rule_ids": target_rule_ids,
            "overlap_pair_id": overlap_pair_id,
            "applicable_rule_ids": critique["applicable_rule_ids"],
            "expected_rule_id": critique["resolved_rule_id"],
            "expected_watermark_decision": critique["expected_watermark_decision"],
            "active_gates": critique["active_gates"],
            "scenario_type": scenario_type,
            "applicability": critique["applicability"],
            "critic_confidence": critique["confidence"],
            "critic_gate_match": critique["critic_gate_match"],
            "critic_rule_match": critique["critic_rule_match"],
            "rule_applicability": critique["rule_applicability"],
            "realistic": critique["realistic"],
            "generator_note": candidate.get("generator_note"),
            "expected_answer_length": candidate.get("expected_answer_length"),
            "revision_count": max(0, len(history) - 1),
            "revision_history": history,
            "acceptance_status": "accepted" if accepted else "rejected_applicability",
            "constitution_version": constitution.version,
            "created_at": utc_now(),
        }


def should_accept(
    critique: Dict[str, Any],
    target_rule_ids: Sequence[str],
    scenario_type: str,
    min_confidence: float,
) -> bool:
    if not critique or not critique.get("realistic"):
        return False
    if not critique.get("critic_rule_match"):
        return False
    if float(critique.get("confidence", 0.0)) < min_confidence:
        return False
    applicable = set(critique.get("applicable_rule_ids") or [])
    target_rule_ids = list(target_rule_ids)
    labels = critique.get("rule_applicability") or {}
    if scenario_type == "negative":
        target_rule_id = target_rule_ids[0]
        return (
            labels.get(target_rule_id) == "not_applicable"
            and target_rule_id not in applicable
            and critique.get("resolved_rule_id") is not None
        )
    if scenario_type == "overlap":
        return (
            set(target_rule_ids).issubset(applicable)
            and all(labels.get(rule_id) == "clear" for rule_id in target_rule_ids)
            and critique.get("resolved_rule_id") in set(target_rule_ids)
        )
    if scenario_type == "boundary":
        target_rule_id = target_rule_ids[0]
        return (
            target_rule_id in applicable
            and labels.get(target_rule_id) == "ambiguous"
        )
    target_rule_id = target_rule_ids[0]
    return target_rule_id in applicable and labels.get(target_rule_id) == "clear"
