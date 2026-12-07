# Copyright (c) 2025 Microsoft Corporation.
"""Calibrate a five-level answer scale and score unseen answers against it."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import random
import uuid
from collections import Counter
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from graphrag_cache import CacheConfig, CacheType
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StringConstraints,
    ValidationError,
    model_validator,
)

from benchmark_qed.autoe.calibrated.cache import (
    CalibratedAbsoluteCache,
    build_cache_metadata,
    compute_cache_key,
    compute_logical_key,
)
from benchmark_qed.autoe.calibrated.state import (
    CalibratedRunState,
    content_fingerprint,
    seal_artifact,
    validate_artifact,
)
from benchmark_qed.autoe.prompts import calibrated as calibrated_prompts
from benchmark_qed.config.model.score import Criteria
from benchmark_qed.config.utils import load_template_file
from benchmark_qed.llm import chat

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import pandas as pd
    from graphrag_llm.completion import LLMCompletion
    from graphrag_storage import Storage

    from benchmark_qed.config.llm_config import LLMConfig

CALIBRATED_PROMPTS = Path(calibrated_prompts.__file__).parent

log: logging.Logger = logging.getLogger(__name__)

_PERCENTILE_ORDER = (50, 75, 25)
_MAX_SEMANTIC_ATTEMPTS = 3
_MAX_EVIDENCE_LENGTH = 2_000
_MAX_RATIONALE_LENGTH = 4_000


class AnswerItem(BaseModel):
    """One answer that can be ranked or classified."""

    id: str
    condition: str
    question_id: str
    question: str
    answer: str


class RankingItem(BaseModel):
    """Ranked item and its one-based position."""

    item_id: str
    model_config = ConfigDict(extra="forbid")

    rank: StrictInt = Field(ge=1)


class BatchRankingResponse(BaseModel):
    """Strict response for a complete answer-batch ranking."""

    model_config = ConfigDict(extra="forbid")

    ranking: list[RankingItem]
    rationale: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class AbsoluteScoreLLMResponse(BaseModel):
    """Provider response before cross-field semantic validation."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "insufficient_evidence"]
    level: StrictInt | None
    confidence: Literal["high", "medium", "low", "n/a"]
    closest_level: StrictInt | None
    second_closest_level: StrictInt | None
    midpoint_relation: Literal["better", "similar", "worse", "insufficient_evidence"]
    is_borderline: StrictBool
    evidence: list[
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    ] = Field(min_length=1, max_length=3)
    rationale: str = Field(default="", min_length=1)


class AbsoluteScoreResponse(AbsoluteScoreLLMResponse):
    """Validated classification against a frozen five-level scale."""

    @model_validator(mode="after")
    def validate_classification(self) -> AbsoluteScoreResponse:
        """Validate relationships that JSON schema alone cannot express."""
        if not self.rationale.strip():
            msg = "rationale must not be empty"
            raise ValueError(msg)
        levels = (self.level, self.closest_level, self.second_closest_level)
        if any(level is not None and not 1 <= level <= 5 for level in levels):
            msg = "all assigned levels must be between 1 and 5"
            raise ValueError(msg)
        if self.status == "insufficient_evidence":
            if (
                any(level is not None for level in levels)
                or self.confidence != "n/a"
                or self.midpoint_relation != "insufficient_evidence"
                or self.is_borderline
            ):
                msg = "insufficient evidence cannot assign classification fields"
                raise ValueError(msg)
            return self
        if (
            None in levels
            or self.confidence == "n/a"
            or self.midpoint_relation == "insufficient_evidence"
        ):
            msg = "successful classification omitted required fields"
            raise ValueError(msg)
        level = self.level
        closest_level = self.closest_level
        second_closest_level = self.second_closest_level
        if level is None or closest_level is None or second_closest_level is None:
            msg = "successful classification omitted required levels"
            raise ValueError(msg)
        if level != closest_level:
            msg = "assigned level must equal closest_level"
            raise ValueError(msg)
        if abs(closest_level - second_closest_level) != 1:
            msg = "closest levels must be distinct and adjacent"
            raise ValueError(msg)
        if self.is_borderline and (
            self.confidence == "high"
            or level != min(closest_level, second_closest_level)
        ):
            msg = "borderline ties must choose the lower level without high confidence"
            raise ValueError(msg)
        return self


def answer_items_from_frame(
    frame: pd.DataFrame,
    *,
    condition: str,
    question_id_key: str = "question_id",
    question_text_key: str = "question_text",
    answer_text_key: str = "answer",
) -> list[AnswerItem]:
    """Convert an answer DataFrame to validated, uniquely identified items."""
    required = {question_id_key, question_text_key, answer_text_key}
    missing = sorted(required - set(frame.columns))
    if missing:
        msg = f"answer file is missing required columns: {', '.join(missing)}"
        raise ValueError(msg)
    items = [
        AnswerItem(
            id=f"{condition}:{row[question_id_key]}",
            condition=condition,
            question_id=str(row[question_id_key]),
            question=str(row[question_text_key]),
            answer=str(row[answer_text_key]),
        )
        for _, row in frame.iterrows()
    ]
    if len({item.id for item in items}) != len(items):
        msg = f"condition {condition!r} contains duplicate question IDs"
        raise ValueError(msg)
    return items


def schedule_batches(
    item_ids: Sequence[str],
    *,
    max_batch_size: int = 5,
    appearances: int = 3,
    seed: int = 0,
) -> list[list[str]]:
    """Create deterministic overlapping batches with balanced appearances."""
    if not 2 <= max_batch_size <= 5:
        msg = "max_batch_size must be between 2 and 5"
        raise ValueError(msg)
    if appearances < 1:
        msg = "appearances must be positive"
        raise ValueError(msg)
    if len(item_ids) != len(set(item_ids)):
        msg = "item IDs must be unique"
        raise ValueError(msg)
    if len(item_ids) < 5:
        msg = "at least five calibration answers are required"
        raise ValueError(msg)

    rng = random.Random(seed)  # ruff: ignore[suspicious-non-cryptographic-random-usage] - deterministic experiment scheduling
    remaining: dict[str, int] = dict.fromkeys(item_ids, appearances)
    previous: tuple[str, ...] = ()
    batches: list[list[str]] = []
    largest = min(max_batch_size, len(item_ids))
    total_slots = len(item_ids) * appearances
    full_batches, remainder = divmod(total_slots, largest)
    batch_sizes = [largest] * full_batches
    if remainder == 1:
        if largest == 2:
            msg = "balanced appearances cannot form two-item batches"
            raise ValueError(msg)
        batch_sizes[-1] -= 1
        batch_sizes.append(2)
    elif remainder >= 2:
        batch_sizes.append(remainder)

    for batch_size in batch_sizes:
        active = [item_id for item_id, count in remaining.items() if count > 0]
        if len(active) < batch_size:
            msg = "scheduler could not avoid duplicate items in a batch"
            raise RuntimeError(msg)
        tie_break = {item_id: rng.random() for item_id in active}
        carry_candidates: list[str] = [
            item_id for item_id in previous if item_id in active
        ]
        carry = sorted(
            carry_candidates,
            key=lambda item_id: (
                -remaining[item_id],
                tie_break[item_id],
                item_id,
            ),
        )[:1]
        alternatives = sorted(
            (item_id for item_id in active if item_id not in previous),
            key=lambda item_id: (
                -remaining[item_id],
                tie_break[item_id],
                item_id,
            ),
        )
        selected = carry + alternatives[: batch_size - len(carry)]
        if len(selected) < batch_size:
            fallback = sorted(
                (item_id for item_id in active if item_id not in selected),
                key=lambda item_id: (
                    -remaining[item_id],
                    tie_break[item_id],
                    item_id,
                ),
            )
            selected.extend(fallback[: batch_size - len(selected)])
        for item_id in selected:
            remaining[item_id] -= 1
        previous = tuple(selected)
        batches.append(selected)

    counts = Counter(item_id for batch in batches for item_id in batch)
    if set(counts.values()) != {appearances}:
        msg = "scheduler failed to balance item appearances"
        raise RuntimeError(msg)
    return batches


def build_refinement_batches(
    ratings: dict[str, float], *, max_batches: int = 5
) -> list[list[str]]:
    """Select closest adjacent pairs from a fixed snapshot of Elo ratings."""
    if max_batches < 0:
        msg = "max_batches cannot be negative"
        raise ValueError(msg)
    ordered = sorted(ratings, key=lambda item_id: (-ratings[item_id], item_id))
    pairs = sorted(
        pairwise(ordered),
        key=lambda pair: (abs(ratings[pair[0]] - ratings[pair[1]]), pair),
    )
    return [list(pair) for pair in pairs[:max_batches]]


def _apply_ranking(
    ratings: dict[str, float], ranking: Sequence[str], *, k_factor: float
) -> None:
    for winner_index, winner in enumerate(ranking):
        for loser in ranking[winner_index + 1 :]:
            expected = 1.0 / (
                1.0 + 10.0 ** ((ratings[loser] - ratings[winner]) / 400.0)
            )
            change = k_factor * (1.0 - expected)
            ratings[winner] += change
            ratings[loser] -= change


def map_ratings_to_levels(ratings: dict[str, float]) -> dict[str, int]:
    """Map relative Elo positions to levels 1 through 5 while preserving ties."""
    if len(ratings) < 5:
        msg = "at least five ratings are required for a five-level scale"
        raise ValueError(msg)
    ascending = sorted(ratings, key=lambda item_id: (ratings[item_id], item_id))
    levels: dict[str, int] = {}
    start = 0
    while start < len(ascending):
        rating = ratings[ascending[start]]
        end = start + 1
        while end < len(ascending) and math.isclose(
            ratings[ascending[end]], rating, rel_tol=0.0, abs_tol=1e-12
        ):
            end += 1
        average_rank = (start + end - 1) / 2.0
        level = 1 + round(4.0 * average_rank / (len(ascending) - 1))
        for item_id in ascending[start:end]:
            levels[item_id] = level
        start = end
    if set(levels.values()) != set(range(1, 6)):
        msg = (
            "calibration did not populate all five levels; add more varied "
            "calibration answers or increase appearances"
        )
        raise ValueError(msg)
    return levels


def select_percentile_exemplars(
    ratings: dict[str, float], levels: dict[str, int]
) -> dict[str, dict[str, str]]:
    """Select p50, p75, and p25 exemplars within every calibrated level."""
    exemplar_sets = {str(percentile): {} for percentile in _PERCENTILE_ORDER}
    for level in range(1, 6):
        members = sorted(
            (
                item_id
                for item_id, assigned_level in levels.items()
                if assigned_level == level
            ),
            key=lambda item_id: (ratings[item_id], item_id),
        )
        if not members:
            msg = f"calibration has no items at level {level}"
            raise ValueError(msg)
        count = len(members)
        indices = {
            25: max(0, int(count * 0.25) - 1),
            50: max(0, int(count * 0.50) - 1),
            75: min(count - 1, int(count * 0.75)),
        }
        if count >= 3:
            if indices[50] == indices[25]:
                indices[50] = min(indices[25] + 1, count - 1)
            if indices[75] == indices[50]:
                indices[75] = min(indices[50] + 1, count - 1)
        for percentile in _PERCENTILE_ORDER:
            exemplar_sets[str(percentile)][str(level)] = members[indices[percentile]]
    return exemplar_sets


def _rating_order(ratings: dict[str, float]) -> list[str]:
    return sorted(ratings, key=lambda item_id: (-ratings[item_id], item_id))


def ranking_stability(
    previous_order: Sequence[str], current_order: Sequence[str]
) -> dict[str, float]:
    """Measure refinement using Spearman correlation and changed pair order."""
    if (
        len(previous_order) != len(current_order)
        or len(set(previous_order)) != len(previous_order)
        or set(previous_order) != set(current_order)
    ):
        msg = "rankings must contain the same unique item IDs"
        raise ValueError(msg)
    count = len(previous_order)
    if count < 2:
        return {"spearman": 1.0, "changed_order_fraction": 0.0}
    current_rank = {item_id: index for index, item_id in enumerate(current_order)}
    squared_differences = sum(
        (index - current_rank[item_id]) ** 2
        for index, item_id in enumerate(previous_order)
    )
    changed = sum(
        current_rank[left] > current_rank[right]
        for index, left in enumerate(previous_order)
        for right in previous_order[index + 1 :]
    )
    return {
        "spearman": 1.0 - 6.0 * squared_differences / (count * (count * count - 1)),
        "changed_order_fraction": changed / (count * (count - 1) // 2),
    }


def _judge_identity(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": metadata["model"],
        "llm_provider": metadata["llm_provider"],
        "configuration_sha256": compute_logical_key(metadata),
    }


def _derive_scale(
    item_by_id: dict[str, AnswerItem],
    criterion: Criteria,
    policy: dict[str, Any],
    judgments: list[dict[str, Any]],
) -> dict[str, Any]:
    """Reconstruct every derived calibration field from canonical judgments."""
    ratings = {item_id: float(policy["initial_rating"]) for item_id in item_by_id}
    batches = schedule_batches(
        list(item_by_id),
        appearances=policy["appearances"],
        max_batch_size=policy["max_batch_size"],
        seed=policy["seed"],
    )
    judgment_index = 0
    baseline: dict[str, Any] = {}
    for phase in ("initial", "refinement"):
        phase_batches = (
            batches
            if phase == "initial"
            else build_refinement_batches(
                ratings, max_batches=policy["refinement_batches"]
            )
        )
        for batch in phase_batches:
            if judgment_index >= len(judgments):
                msg = "Calibration is missing scheduled judgments."
                raise ValueError(msg)
            judgment = judgments[judgment_index]
            aliases = _ranking_aliases([item_by_id[item_id] for item_id in batch])
            if (
                judgment["batch_index"] != judgment_index
                or judgment["phase"] != phase
                or judgment["batch"] != batch
                or judgment["aliases"] != aliases
            ):
                msg = "Calibration judgment does not match canonical scheduling."
                raise ValueError(msg)
            response = BatchRankingResponse(
                ranking=[
                    RankingItem(item_id=item_id, rank=index)
                    for index, item_id in enumerate(judgment["ranking"], start=1)
                ],
                rationale=judgment["rationale"],
            )
            error = _ranking_validation_error(response, batch)
            if error is not None:
                msg = f"Invalid persisted calibration ranking: {error}"
                raise ValueError(msg)
            _apply_ranking(ratings, judgment["ranking"], k_factor=policy["k_factor"])
            judgment_index += 1
        if phase == "initial":
            baseline = {"ratings": ratings.copy(), "order": _rating_order(ratings)}
    if judgment_index != len(judgments):
        msg = "Calibration contains unexpected judgments."
        raise ValueError(msg)
    levels = map_ratings_to_levels(ratings)
    return {
        "criterion": criterion.model_dump(),
        "ratings": ratings,
        "levels": levels,
        "exemplar_sets": select_percentile_exemplars(ratings, levels),
        "judgments": judgments,
        "initial_baseline": baseline,
        "stability": ranking_stability(baseline["order"], _rating_order(ratings)),
    }


def _validate_calibration(calibration: dict[str, Any], judge: dict[str, Any]) -> None:
    validate_artifact(calibration)
    manifest = calibration["manifest"]
    if (
        calibration.get("method") != "calibrated_absolute"
        or calibration.get("manifest_sha256") != content_fingerprint(manifest)
        or {item["id"]: item for item in manifest["items"]} != calibration["items"]
        or len(manifest["items"]) != len(calibration["items"])
        or {criterion["name"]: criterion for criterion in manifest["criteria"]}
        != {name: scale["criterion"] for name, scale in calibration["scales"].items()}
        or manifest["policy"] != calibration["policy"]
    ):
        msg = "Calibration provenance does not match its contents."
        raise ValueError(msg)
    if manifest["judge"] != judge:
        msg = (
            "Scoring must use the same judge configuration and prompts as calibration."
        )
        raise ValueError(msg)
    items = {item["id"]: AnswerItem.model_validate(item) for item in manifest["items"]}
    if any(key != item.id for key, item in items.items()):
        msg = "Calibration item IDs do not match their stored keys."
        raise ValueError(msg)
    for name, scale in calibration["scales"].items():
        criterion = Criteria.model_validate(scale["criterion"])
        if criterion.name != name or scale != _derive_scale(
            items, criterion, calibration["policy"], scale["judgments"]
        ):
            msg = "Calibration derived fields do not match canonical replay."
            raise ValueError(msg)


def _blinded_item(item: AnswerItem, alias: str) -> dict[str, str]:
    return {"id": alias, "question": item.question, "answer": item.answer}


def _ranking_aliases(batch: list[AnswerItem]) -> dict[str, str]:
    return {f"item-{index:03d}": item.id for index, item in enumerate(batch, start=1)}


def _ranking_messages(
    batch: list[AnswerItem], criterion: Criteria
) -> list[dict[str, str]]:
    system_prompt = load_template_file(CALIBRATED_PROMPTS / "ranking_system_prompt.txt")
    user_prompt = load_template_file(CALIBRATED_PROMPTS / "ranking_user_prompt.txt")
    return [
        {
            "role": "system",
            "content": system_prompt.substitute().strip(),
        },
        {
            "role": "user",
            "content": user_prompt.substitute(
                criterion=json.dumps(criterion.model_dump(), sort_keys=True),
                items=json.dumps(
                    [
                        _blinded_item(item, f"item-{index:03d}")
                        for index, item in enumerate(batch, start=1)
                    ],
                    sort_keys=True,
                ),
            ).strip(),
        },
    ]


def _ranking_validation_error(
    response: BatchRankingResponse,
    expected_ids: list[str],
) -> str | None:
    """Describe semantic ranking-contract violations for a correction attempt."""
    actual_ids = [item.item_id for item in response.ranking]
    expected = set(expected_ids)
    actual = set(actual_ids)
    ranks = [item.rank for item in response.ranking]
    expected_ranks = list(range(1, len(expected_ids) + 1))
    errors = []
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    duplicates = sorted(
        item_id for item_id, count in Counter(actual_ids).items() if count > 1
    )
    if missing:
        errors.append(f"missing item IDs: {missing}")
    if unexpected:
        errors.append(f"unexpected item IDs: {unexpected}")
    if duplicates:
        errors.append(f"duplicate item IDs: {duplicates}")
    if len(actual_ids) != len(expected_ids):
        errors.append(f"returned {len(actual_ids)} items; expected {len(expected_ids)}")
    if sorted(ranks) != expected_ranks:
        errors.append(
            f"ranks must be consecutive {expected_ranks}; received {sorted(ranks)}"
        )
    return "; ".join(errors) or None


async def _rank_batch(
    llm: LLMCompletion,
    llm_config: LLMConfig,
    batch: list[AnswerItem],
    criterion: Criteria,
    cache: CalibratedAbsoluteCache | None = None,
    cache_metadata: dict[str, Any] | None = None,
    phase: Literal["initial", "refinement"] = "initial",
    judgment_id: str = "",
) -> BatchRankingResponse:
    if cache is None or cache_metadata is None:
        return await _rank_batch_impl(llm, llm_config, batch, criterion)
    logical_key = compute_logical_key({
        "operation": "refine_batch" if phase == "refinement" else "rank_batch",
        "items": [item.model_dump() for item in batch],
        "criterion": criterion.model_dump(),
        "judgment_id": judgment_id,
    })
    cache_key = compute_cache_key(logical_key, cache_metadata)
    owner_id = uuid.uuid4().hex
    while True:
        cached = await cache.get(cache_key)
        if cached is not None:
            response = BatchRankingResponse.model_validate(cached)
            validation_error = _ranking_validation_error(
                response, [item.id for item in batch]
            )
            if validation_error is not None:
                msg = f"Invalid cached batch ranking: {validation_error}"
                raise RuntimeError(msg)
            return response
        if await cache.claim(cache_key, owner_id):
            cached = await cache.get(cache_key)
            if cached is not None:
                cache.release(cache_key, owner_id)
                return BatchRankingResponse.model_validate(cached)
            break
        await asyncio.sleep(0.1)

    heartbeat = asyncio.create_task(_renew_cache_lease(cache, cache_key, owner_id))
    try:
        response = await _rank_batch_impl(llm, llm_config, batch, criterion)
        published = await cache.publish(
            cache_key,
            response.model_dump(),
            cache_metadata,
            owner_id=owner_id,
            logical_key=logical_key,
        )
        if not published.accepted and published.value is None:
            log.warning(
                "Calibration cache lease was lost for key %s; the validated "
                "ranking is not cached and may be recomputed on a rerun.",
                cache_key,
            )
            return response
        return BatchRankingResponse.model_validate(published.value)
    finally:
        heartbeat.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await heartbeat
        cache.release(cache_key, owner_id)


async def _renew_cache_lease(
    cache: CalibratedAbsoluteCache, cache_key: str, owner_id: str
) -> None:
    while True:
        await asyncio.sleep(max(0.1, cache.lease_ttl_seconds / 3))
        cache.renew(cache_key, owner_id)


async def _rank_batch_impl(
    llm: LLMCompletion,
    llm_config: LLMConfig,
    batch: list[AnswerItem],
    criterion: Criteria,
) -> BatchRankingResponse:
    messages = _ranking_messages(batch, criterion)
    aliases = _ranking_aliases(batch)
    expected_ids = list(aliases)
    last_error = "LLM did not return a structured BatchRankingResponse"
    for attempt in range(1, _MAX_SEMANTIC_ATTEMPTS + 1):
        response = (
            await chat(
                llm,
                messages=messages,
                response_format=BatchRankingResponse,
                **llm_config.call_args,
            )
        ).formatted_response
        if response is None:
            last_error = "response was not a structured BatchRankingResponse"
        else:
            validation_error = _ranking_validation_error(response, expected_ids)
            if validation_error is None:
                return response.model_copy(
                    update={
                        "ranking": [
                            RankingItem(item_id=aliases[item.item_id], rank=item.rank)
                            for item in response.ranking
                        ]
                    }
                )
            last_error = validation_error
            messages.extend([
                {
                    "role": "assistant",
                    "content": response.model_dump_json(),
                },
                {
                    "role": "user",
                    "content": (
                        "Your ranking violated the required contract: "
                        f"{validation_error}. Return a corrected ranking using "
                        f"exactly these item IDs once each: {expected_ids}. "
                        f"Use consecutive ranks 1 through {len(expected_ids)}."
                    ),
                },
            ])
        if attempt == _MAX_SEMANTIC_ATTEMPTS:
            break
    msg = (
        f"LLM returned an invalid ranking after {_MAX_SEMANTIC_ATTEMPTS} attempts "
        f"for criterion {criterion.name!r}; {last_error}"
    )
    raise RuntimeError(msg)


async def _rank_batches_bounded(
    *,
    llm: LLMCompletion,
    llm_config: LLMConfig,
    batches: list[list[str]],
    item_by_id: dict[str, AnswerItem],
    criterion: Criteria,
    cache: CalibratedAbsoluteCache,
    cache_metadata: dict[str, Any],
    phase: Literal["initial", "refinement"] = "initial",
    run: CalibratedRunState,
    progress_callback: Callable[[str, str, int, int], None] | None = None,
) -> list[BatchRankingResponse]:
    """Rank batches without allowing cache work to exceed request concurrency."""
    if progress_callback is not None:
        progress_callback(criterion.name, phase, 0, len(batches))
    work_queue: asyncio.Queue[tuple[int, list[str]]] = asyncio.Queue()
    for batch_index, batch in enumerate(batches):
        work_queue.put_nowait((batch_index, batch))
    responses: dict[int, BatchRankingResponse] = {}

    async def worker() -> None:
        while True:
            try:
                batch_index, batch = work_queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            request = {
                "criterion": criterion.name,
                "phase": phase,
                "batch_index": batch_index,
                "batch": batch,
            }
            stored = run.get(request)
            if stored is not None:
                response = BatchRankingResponse.model_validate(stored)
            else:
                response = await _rank_batch(
                    llm,
                    llm_config,
                    [item_by_id[item_id] for item_id in batch],
                    criterion,
                    cache,
                    cache_metadata,
                    phase,
                    f"{run.manifest_sha256}:{content_fingerprint(request)}",
                )
            error = _ranking_validation_error(response, batch)
            if error is not None:
                msg = f"Invalid calibration ranking: {error}"
                raise ValueError(msg)
            if stored is None:
                await run.record(request, response.model_dump())
            responses[batch_index] = response
            if progress_callback is not None:
                progress_callback(criterion.name, phase, len(responses), len(batches))

    worker_count = max(1, min(llm_config.concurrent_requests, len(batches)))
    tasks = [asyncio.create_task(worker()) for _ in range(worker_count)]
    await _gather_workers(tasks)
    return [responses[index] for index in range(len(batches))]


async def _gather_workers(tasks: list[asyncio.Task[None]]) -> None:
    """Keep concurrent successes durable even when another worker fails."""
    try:
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)
    except BaseException:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    for outcome in outcomes:
        if isinstance(outcome, BaseException):
            raise outcome


async def calibrate_answers(
    *,
    llm: LLMCompletion,
    llm_config: LLMConfig,
    items: list[AnswerItem],
    criteria: list[Criteria],
    max_batch_size: int = 5,
    appearances: int = 3,
    refinement_batches: int = 8,
    seed: int = 0,
    k_factor: float = 24.0,
    initial_rating: float = 1500.0,
    cache_config: CacheConfig | None = None,
    state_storage: Storage | None = None,
    state_key: str = "calibration_run.json",
    resume: bool = False,
    progress_callback: Callable[[str, str, int, int], None] | None = None,
) -> dict[str, Any]:
    """Build hash-bound scales; optionally checkpoint and resume via storage.

    The progress callback receives criterion, phase, completed batches, and total
    batches at phase start and after each validated batch, including reused work.
    """
    if not math.isfinite(k_factor) or k_factor <= 0:
        msg = "k_factor must be positive"
        raise ValueError(msg)
    if not math.isfinite(initial_rating):
        msg = "initial_rating must be finite"
        raise ValueError(msg)
    if refinement_batches < 0:
        msg = "refinement_batches cannot be negative"
        raise ValueError(msg)
    if not criteria:
        msg = "at least one calibration criterion is required"
        raise ValueError(msg)
    criterion_names = [criterion.name for criterion in criteria]
    if len(criterion_names) != len(set(criterion_names)):
        msg = "calibration criteria names must be unique"
        raise ValueError(msg)
    item_by_id = {item.id: item for item in items}
    if len(item_by_id) != len(items):
        msg = "calibration item IDs must be unique"
        raise ValueError(msg)
    batches = schedule_batches(
        list(item_by_id),
        max_batch_size=max_batch_size,
        appearances=appearances,
        seed=seed,
    )
    cache = CalibratedAbsoluteCache(
        cache_config or CacheConfig(type=CacheType.Noop, storage=None)
    )
    cache_metadata = build_cache_metadata(
        model=llm_config.model,
        llm_provider=str(llm_config.llm_provider),
        init_args=llm_config.init_args,
        call_args=llm_config.call_args,
        custom_providers=[
            provider.model_dump(mode="json") for provider in llm_config.custom_providers
        ],
    )
    policy = {
        "max_batch_size": max_batch_size,
        "appearances": appearances,
        "refinement_batches": refinement_batches,
        "seed": seed,
        "k_factor": k_factor,
        "initial_rating": initial_rating,
    }
    manifest = {
        "mode": "calibrated_absolute",
        "items": [item.model_dump() for item in items],
        "criteria": [criterion.model_dump() for criterion in criteria],
        "policy": policy,
        "judge": _judge_identity(cache_metadata),
    }
    run = CalibratedRunState(state_storage, state_key, manifest)
    await run.open(resume=resume)
    scales: dict[str, Any] = {}
    for criterion in criteria:
        ratings = dict.fromkeys(item_by_id, initial_rating)
        judgments = []
        for phase in ("initial", "refinement"):
            phase_batches = (
                batches
                if phase == "initial"
                else build_refinement_batches(ratings, max_batches=refinement_batches)
            )
            responses = await _rank_batches_bounded(
                llm=llm,
                llm_config=llm_config,
                batches=phase_batches,
                item_by_id=item_by_id,
                criterion=criterion,
                cache=cache,
                cache_metadata=cache_metadata,
                phase=phase,
                run=run,
                progress_callback=progress_callback,
            )
            for batch, response in zip(phase_batches, responses, strict=True):
                ranking = [
                    ranked.item_id
                    for ranked in sorted(response.ranking, key=lambda item: item.rank)
                ]
                _apply_ranking(ratings, ranking, k_factor=k_factor)
                judgments.append({
                    "batch_index": len(judgments),
                    "phase": phase,
                    "batch": batch,
                    "ranking": ranking,
                    "rationale": response.rationale,
                    "aliases": _ranking_aliases([
                        item_by_id[item_id] for item_id in batch
                    ]),
                })
        scales[criterion.name] = _derive_scale(item_by_id, criterion, policy, judgments)
    result = seal_artifact({
        "schema_version": 2,
        "complete": True,
        "method": "calibrated_absolute",
        "manifest": manifest,
        "manifest_sha256": run.manifest_sha256,
        "policy": policy,
        "items": {item_id: item.model_dump() for item_id, item in item_by_id.items()},
        "scales": scales,
    })
    await run.finish(result)
    return result


def _exemplar_messages(
    target: AnswerItem,
    exemplars: dict[int, AnswerItem],
    criterion: Criteria,
) -> list[dict[str, str]]:
    system_prompt = load_template_file(
        CALIBRATED_PROMPTS / "exemplar_system_prompt.txt"
    )
    user_prompt = load_template_file(CALIBRATED_PROMPTS / "exemplar_user_prompt.txt")
    return [
        {
            "role": "system",
            "content": system_prompt.substitute().strip(),
        },
        {
            "role": "user",
            "content": user_prompt.substitute(
                criterion=json.dumps(criterion.model_dump(), sort_keys=True),
                reference_exemplars=json.dumps(
                    [
                        {
                            "item": _blinded_item(exemplars[level], f"level-{level}"),
                            "level": level,
                        }
                        for level in sorted(exemplars)
                    ],
                    sort_keys=True,
                ),
                target=json.dumps(_blinded_item(target, "target"), sort_keys=True),
            ).strip(),
        },
    ]


async def _score_one_pass(
    llm: LLMCompletion,
    llm_config: LLMConfig,
    target: AnswerItem,
    exemplars: dict[int, AnswerItem],
    criterion: Criteria,
    cache: CalibratedAbsoluteCache | None = None,
    cache_metadata: dict[str, Any] | None = None,
    judgment_id: str = "",
) -> AbsoluteScoreResponse:
    if cache is None or cache_metadata is None:
        return await _score_one_pass_impl(llm, llm_config, target, exemplars, criterion)
    logical_key = compute_logical_key({
        "operation": "score_exemplars",
        "target": target.model_dump(),
        "exemplars": {
            str(level): exemplar.model_dump()
            for level, exemplar in sorted(exemplars.items())
        },
        "criterion": criterion.model_dump(),
        "judgment_id": judgment_id,
    })
    cache_key = compute_cache_key(logical_key, cache_metadata)
    owner_id = uuid.uuid4().hex
    while True:
        cached = await cache.get(cache_key)
        if cached is not None:
            return AbsoluteScoreResponse.model_validate(cached)
        if await cache.claim(cache_key, owner_id):
            cached = await cache.get(cache_key)
            if cached is not None:
                cache.release(cache_key, owner_id)
                return AbsoluteScoreResponse.model_validate(cached)
            break
        await asyncio.sleep(0.1)

    heartbeat = asyncio.create_task(_renew_cache_lease(cache, cache_key, owner_id))
    try:
        response = await _score_one_pass_impl(
            llm, llm_config, target, exemplars, criterion
        )
        published = await cache.publish(
            cache_key,
            response.model_dump(),
            cache_metadata,
            owner_id=owner_id,
            logical_key=logical_key,
        )
        if not published.accepted and published.value is None:
            log.warning(
                "Scoring cache lease was lost for key %s; the validated "
                "judgment is not cached and may be recomputed on a rerun.",
                cache_key,
            )
            return response
        return AbsoluteScoreResponse.model_validate(published.value)
    finally:
        heartbeat.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await heartbeat
        cache.release(cache_key, owner_id)


async def _score_one_pass_impl(
    llm: LLMCompletion,
    llm_config: LLMConfig,
    target: AnswerItem,
    exemplars: dict[int, AnswerItem],
    criterion: Criteria,
) -> AbsoluteScoreResponse:
    messages = _exemplar_messages(target, exemplars, criterion)
    last_error = "response was not a structured AbsoluteScoreLLMResponse"
    for attempt in range(1, _MAX_SEMANTIC_ATTEMPTS + 1):
        response = (
            await chat(
                llm,
                messages=messages,
                response_format=AbsoluteScoreLLMResponse,
                **llm_config.call_args,
            )
        ).formatted_response
        if response is None:
            last_error = "response was not a structured AbsoluteScoreLLMResponse"
        else:
            try:
                payload = response.model_dump()
                evidence = [
                    item.strip()[:_MAX_EVIDENCE_LENGTH] for item in response.evidence
                ]
                payload["evidence"] = evidence
                rationale = response.rationale.strip()
                payload["rationale"] = rationale[:_MAX_RATIONALE_LENGTH]
                return AbsoluteScoreResponse.model_validate(payload)
            except ValidationError as error:
                last_error = "; ".join(
                    str(item["msg"]) for item in error.errors(include_url=False)
                )
                messages.extend([
                    {
                        "role": "assistant",
                        "content": response.model_dump_json(),
                    },
                    {
                        "role": "user",
                        "content": (
                            "Your classification violated the required contract: "
                            f"{last_error}. Return a corrected classification. "
                            "For insufficient_evidence, all level fields must be "
                            "null, confidence must be n/a, midpoint_relation must "
                            "be insufficient_evidence, and is_borderline must be "
                            "false. For ok, assign valid adjacent closest levels "
                            "and make level equal closest_level."
                        ),
                    },
                ])
        if attempt == _MAX_SEMANTIC_ATTEMPTS:
            break
    msg = (
        f"LLM returned an invalid absolute score after "
        f"{_MAX_SEMANTIC_ATTEMPTS} attempts for target {target.id!r} and "
        f"criterion {criterion.name!r}; {last_error}"
    )
    raise RuntimeError(msg)


def _vote_levels(levels: list[int]) -> int:
    counts = {level: levels.count(level) for level in set(levels)}
    highest_count = max(counts.values())
    tied = sorted(level for level, count in counts.items() if count == highest_count)
    return tied[len(tied) // 2]


def aggregate_passes(
    target_id: str,
    criterion: str,
    pass_records: list[dict[str, Any]],
    requested_passes: int,
) -> dict[str, Any]:
    """Aggregate percentile passes using majority and middle-most tie voting."""
    scored = [
        record
        for record in pass_records
        if record["result"]["status"] == "ok" and record["result"]["level"] is not None
    ]
    if not scored:
        representative = pass_records[0]["result"]
        return {
            "target_id": target_id,
            "criteria": criterion,
            "status": "insufficient_evidence",
            "level": None,
            "confidence": "n/a",
            "confidence_score": 0.0,
            "is_borderline": False,
            "evidence": representative["evidence"],
            "rationale": (
                "No scoring pass found sufficient evidence. "
                f"Completed passes: {len(pass_records)}/{requested_passes}."
            ),
            "votes": [],
            "vote_agreement": 0.0,
        }

    votes = [record["result"]["level"] for record in scored]
    final_level = _vote_levels(votes)
    representative_record = next(
        record for record in scored if record["result"]["level"] == final_level
    )
    representative = representative_record["result"]
    agreement = votes.count(final_level) / len(votes)
    base_confidence = {"high": 0.9, "medium": 0.7, "low": 0.45}[
        representative["confidence"]
    ]
    confidence_score = base_confidence * (0.7 + 0.3 * agreement)
    if len(scored) < requested_passes:
        confidence_score *= len(scored) / requested_passes
    confidence = (
        "high"
        if confidence_score >= 0.8
        else "medium"
        if confidence_score >= 0.55
        else "low"
    )
    vote_text = ", ".join(
        f"p{record['percentile']}={record['result']['level']}" for record in scored
    )
    return {
        "target_id": target_id,
        "criteria": criterion,
        "status": "ok",
        "level": final_level,
        "confidence": confidence,
        "confidence_score": round(confidence_score, 4),
        "closest_level": representative["closest_level"],
        "second_closest_level": representative["second_closest_level"],
        "midpoint_relation": representative["midpoint_relation"],
        "is_borderline": representative["is_borderline"] or len(set(votes)) > 1,
        "evidence": representative["evidence"],
        "rationale": (
            f"{representative['rationale']} "
            f"[Pass votes: {vote_text} -> Level {final_level}]"
        ),
        "votes": votes,
        "vote_agreement": agreement,
    }


async def score_answers(
    *,
    llm: LLMCompletion,
    llm_config: LLMConfig,
    targets: list[AnswerItem],
    calibration: dict[str, Any],
    passes: Literal[1, 3] = 3,
    cache_config: CacheConfig | None = None,
    complete_callback: Callable[[str], None] | None = None,
    state_storage: Storage | None = None,
    state_key: str = "scoring_run.json",
    resume: bool = False,
) -> list[dict[str, Any]]:
    """Verify a frozen scale and score targets with optional persistent resume."""
    if passes not in {1, 3}:
        msg = "calibrated absolute scoring supports exactly one or three passes"
        raise ValueError(msg)
    if calibration.get("method") != "calibrated_absolute":
        msg = "calibration state uses an unsupported method"
        raise ValueError(msg)
    if len({target.id for target in targets}) != len(targets):
        msg = "target item IDs must be unique"
        raise ValueError(msg)
    reference_items = {
        item_id: AnswerItem.model_validate(item)
        for item_id, item in calibration["items"].items()
    }
    cache = CalibratedAbsoluteCache(
        cache_config or CacheConfig(type=CacheType.Noop, storage=None)
    )
    cache_metadata = build_cache_metadata(
        model=llm_config.model,
        llm_provider=str(llm_config.llm_provider),
        init_args=llm_config.init_args,
        call_args=llm_config.call_args,
        custom_providers=[
            provider.model_dump(mode="json") for provider in llm_config.custom_providers
        ],
    )
    _validate_calibration(calibration, _judge_identity(cache_metadata))
    manifest = {
        "mode": "calibrated_absolute_scoring",
        "targets": [target.model_dump() for target in targets],
        "reference_sha256": calibration["artifact_sha256"],
        "judge": _judge_identity(cache_metadata),
        "passes": passes,
        "percentile_order": list(_PERCENTILE_ORDER[:passes]),
    }
    run = CalibratedRunState(state_storage, state_key, manifest)
    await run.open(resume=resume)
    percentiles = _PERCENTILE_ORDER[:passes]
    jobs: list[tuple[AnswerItem, dict[int, AnswerItem], Criteria, str]] = []
    job_metadata = []
    for target in targets:
        for criterion_name, scale in calibration["scales"].items():
            criterion = Criteria.model_validate(scale["criterion"])
            for percentile in percentiles:
                exemplar_ids = scale["exemplar_sets"][str(percentile)]
                if set(exemplar_ids) != {str(level) for level in range(1, 6)}:
                    msg = (
                        f"criterion {criterion_name!r} does not contain all five "
                        f"p{percentile} exemplars"
                    )
                    raise ValueError(msg)
                exemplars = {
                    level: reference_items[exemplar_ids[str(level)]]
                    for level in range(1, 6)
                }
                jobs.append((target, exemplars, criterion, criterion_name))
                job_metadata.append((target, criterion_name, percentile))

    work_queue: asyncio.Queue[
        tuple[int, tuple[AnswerItem, dict[int, AnswerItem], Criteria, str]]
    ] = asyncio.Queue()
    for job_index, job in enumerate(jobs):
        work_queue.put_nowait((job_index, job))
    response_by_index: dict[int, AbsoluteScoreResponse] = {}

    async def worker() -> None:
        while True:
            try:
                job_index, job = work_queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            target, exemplars, criterion, criterion_name = job
            percentile = job_metadata[job_index][2]
            request = {
                "target_id": target.id,
                "criterion": criterion_name,
                "percentile": percentile,
            }
            stored = run.get(request)
            if stored is not None:
                response = AbsoluteScoreResponse.model_validate(stored)
            else:
                response = await _score_one_pass(
                    llm,
                    llm_config,
                    target,
                    exemplars,
                    criterion,
                    cache,
                    cache_metadata,
                    f"{run.manifest_sha256}:{content_fingerprint(request)}",
                )
                await run.record(request, response.model_dump())
            response_by_index[job_index] = response
            if complete_callback is not None:
                complete_callback(criterion_name)

    worker_count = max(1, min(llm_config.concurrent_requests, len(jobs)))
    tasks = [asyncio.create_task(worker()) for _ in range(worker_count)]
    await _gather_workers(tasks)
    responses = [response_by_index[index] for index in range(len(jobs))]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    target_by_id = {target.id: target for target in targets}
    for metadata, response in zip(job_metadata, responses, strict=True):
        target, criterion_name, percentile = metadata
        grouped.setdefault((target.id, criterion_name), []).append({
            "percentile": percentile,
            "result": response.model_dump(),
        })

    results = []
    for (target_id, criterion_name), pass_records in grouped.items():
        result = aggregate_passes(
            target_id, criterion_name, pass_records, requested_passes=passes
        )
        target = target_by_id[target_id]
        result.update({
            "condition": target.condition,
            "question_id": target.question_id,
            "question": target.question,
            "answer": target.answer,
            "pass_results": pass_records,
        })
        results.append(result)
    await run.finish(results)
    return results
