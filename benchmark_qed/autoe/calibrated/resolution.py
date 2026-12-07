# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Isolated QED-only comparison of frozen five- and ten-level answer scales."""

# ruff: file-ignore[private-member-access] - preserve the live five-level implementation and its source-bound checkpoints

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from graphrag_storage.file_storage import FileStorage
from pydantic import Field, StrictInt, ValidationError, model_validator
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

from benchmark_qed.autoe.calibrated import scoring as qed
from benchmark_qed.autoe.calibrated.state import (
    CalibratedRunState,
    content_fingerprint,
    seal_artifact,
    validate_artifact,
    write_state,
)
from benchmark_qed.config.model.score import Criteria
from benchmark_qed.llm import chat

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from graphrag_llm.completion import LLMCompletion

    from benchmark_qed.config.llm_config import LLMConfig

log = logging.getLogger(__name__)
_PROMPT = Path(__file__).with_name("resolution_system_prompt.txt")
_PERCENTILES = (50, 75, 25)


class TenLevelScoreResponse(qed.AbsoluteScoreLLMResponse):
    """Apply the QED classification contract to levels 1 through 10."""

    level: StrictInt | None = Field(ge=1, le=10)
    closest_level: StrictInt | None = Field(ge=1, le=10)
    second_closest_level: StrictInt | None = Field(ge=1, le=10)

    @model_validator(mode="after")
    def validate_classification(self) -> TenLevelScoreResponse:
        """Require complete classifications, adjacent alternatives, and lower ties."""
        if not self.rationale.strip():
            msg = "rationale must not be empty"
            raise ValueError(msg)
        levels = (self.level, self.closest_level, self.second_closest_level)
        if self.status == "insufficient_evidence":
            if (
                any(level is not None for level in levels)
                or self.confidence != "n/a"
                or self.midpoint_relation != "insufficient_evidence"
                or self.is_borderline
            ):
                msg = "insufficient evidence cannot assign classification fields"
                raise ValueError(msg)
        elif (
            self.level is None
            or self.closest_level is None
            or self.second_closest_level is None
            or self.confidence == "n/a"
            or self.midpoint_relation == "insufficient_evidence"
            or self.level != self.closest_level
            or abs(self.closest_level - self.second_closest_level) != 1
            or (
                self.is_borderline
                and (
                    self.confidence == "high"
                    or self.level != min(self.closest_level, self.second_closest_level)
                )
            )
        ):
            msg = "ok requires valid adjacent levels, matching closest_level, and lower borderline ties"
            raise ValueError(msg)
        return self


def map_resolution_levels(
    ratings: dict[str, float], level_count: int
) -> dict[str, int]:
    """Use QED's rank mapping with the requested number of populated levels."""
    if level_count not in (5, 10) or len(ratings) < level_count:
        msg = "Resolution requires 5 or 10 levels and at least one rating per level."
        raise ValueError(msg)
    if not all(math.isfinite(value) for value in ratings.values()):
        msg = "Reference ratings must be finite."
        raise ValueError(msg)
    ascending = sorted(ratings, key=lambda item_id: (ratings[item_id], item_id))
    levels: dict[str, int] = {}
    start = 0
    while start < len(ascending):
        end = start + 1
        while end < len(ascending) and math.isclose(
            ratings[ascending[end]],
            ratings[ascending[start]],
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            end += 1
        level = 1 + round(
            (level_count - 1) * (start + end - 1) / 2 / (len(ascending) - 1)
        )
        levels.update(dict.fromkeys(ascending[start:end], level))
        start = end
    if set(levels.values()) != set(range(1, level_count + 1)):
        msg = f"Reference ratings do not populate all {level_count} levels."
        raise ValueError(msg)
    return levels


def _exemplar_ids(
    ratings: dict[str, float], levels: dict[str, int]
) -> dict[str, dict[str, str]]:
    sets: dict[str, dict[str, str]] = {str(p): {} for p in _PERCENTILES}
    for level in sorted(set(levels.values())):
        members = sorted(
            (item_id for item_id in ratings if levels[item_id] == level),
            key=lambda item_id: (ratings[item_id], item_id),
        )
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
        for percentile, index in indices.items():
            sets[str(percentile)][str(level)] = members[index]
    return sets


def _implementation_identity() -> str:
    return content_fingerprint({
        path.name: path.read_text(encoding="utf-8")
        for path in (
            Path(__file__),
            Path(qed.__file__),
            _PROMPT,
            qed.CALIBRATED_PROMPTS / "exemplar_system_prompt.txt",
            qed.CALIBRATED_PROMPTS / "exemplar_user_prompt.txt",
        )
    })


@dataclass(frozen=True)
class ResolutionExperiment:
    """A sealed, standalone artifact derived from existing QED Elo ratings."""

    artifact: dict[str, Any]


def build_resolution_experiment(
    calibration: dict[str, Any], llm_config: LLMConfig
) -> ResolutionExperiment:
    """Replay the existing calibration and derive ten anchors without model calls."""
    from benchmark_qed.autoe.calibrated.parity import _model_metadata

    judge = qed._judge_identity(_model_metadata(llm_config))
    qed._validate_calibration(calibration, judge)
    scales: dict[str, Any] = {}
    for name, scale in calibration["scales"].items():
        ratings = scale["ratings"]
        if (
            map_resolution_levels(ratings, 5) != scale["levels"]
            or _exemplar_ids(ratings, scale["levels"]) != scale["exemplar_sets"]
        ):
            msg = "Five-level resolution derivation does not match the saved QED ruler."
            raise ValueError(msg)
        ten_levels = map_resolution_levels(ratings, 10)
        scales[name] = {
            "criterion": scale["criterion"],
            "ratings": ratings,
            "5": {
                "levels": scale["levels"],
                "exemplar_sets": scale["exemplar_sets"],
            },
            "10": {
                "levels": ten_levels,
                "exemplar_sets": _exemplar_ids(ratings, ten_levels),
            },
        }
    return ResolutionExperiment(
        seal_artifact({
            "schema_version": 2,
            "complete": True,
            "method": "qed-scale-resolution-v1",
            "source_calibration_sha256": calibration["artifact_sha256"],
            "judge": judge,
            "implementation_sha256": _implementation_identity(),
            "items": calibration["items"],
            "scales": scales,
        })
    )


async def save_resolution_experiment(
    experiment: ResolutionExperiment, output_dir: Path
) -> None:
    """Persist the derived ruler atomically, never replacing a different study."""
    validate_artifact(experiment.artifact)
    storage = FileStorage(base_dir=str(output_dir))
    existing = await storage.get("calibration.json")
    if existing is not None and json.loads(existing) != experiment.artifact:
        msg = "Resolution calibration already exists with different provenance; use a new output directory."
        raise ValueError(msg)
    if existing is None:
        await write_state(storage, "calibration.json", experiment.artifact)


def _messages(
    target: qed.AnswerItem, exemplars: dict[int, qed.AnswerItem], criterion: Criteria
) -> list[dict[str, str]]:
    messages = qed._exemplar_messages(target, exemplars, criterion)
    messages[0]["content"] = _PROMPT.read_text(encoding="utf-8").strip()
    payload = json.loads(messages[1]["content"])
    payload["policy"]["steps"][0] = (
        "Compare with Level 5 first (the lower central exemplar), then inspect Level 6 "
        "and move through the relevant exemplars to find the closest level."
    )
    messages[1]["content"] = json.dumps(payload, sort_keys=True)
    return messages


async def _score_ten(
    llm: LLMCompletion, config: LLMConfig, messages: list[dict[str, str]]
) -> TenLevelScoreResponse:
    messages = list(messages)
    error_text = "No structured response."
    for attempt in range(3):
        response = (
            await chat(
                llm,
                messages=messages,
                response_format=qed.AbsoluteScoreLLMResponse,
                **config.call_args,
            )
        ).formatted_response
        if response is not None:
            payload = response.model_dump()
            payload["evidence"] = [s.strip()[:2_000] for s in response.evidence]
            payload["rationale"] = response.rationale.strip()[:4_000]
            try:
                return TenLevelScoreResponse.model_validate(payload)
            except ValidationError as error:
                error_text = "; ".join(
                    str(item["msg"]) for item in error.errors(include_url=False)
                )
                messages.extend([
                    {"role": "assistant", "content": response.model_dump_json()},
                    {
                        "role": "user",
                        "content": f"Correct the classification contract violation: {error_text}. Levels must be 1 through 10; choose distinct adjacent alternatives and the lower level for borderline ties.",
                    },
                ])
        else:
            error_text = "No structured response."
        log.warning(
            "Invalid ten-level response, attempt %s/3: %s", attempt + 1, error_text
        )
    msg = f"Invalid ten-level score after three attempts: {error_text}"
    raise RuntimeError(msg)


async def score_resolution(
    *,
    llm: LLMCompletion,
    llm_config: LLMConfig,
    experiment: ResolutionExperiment,
    targets: Sequence[qed.AnswerItem],
    output_dir: Path,
    question_set: str,
    replicate: int = 0,
    level_counts: tuple[int, ...] = (5, 10),
    complete_callback: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Run fresh 5/10 classifications, saving each successful pass for auto-resume."""
    from benchmark_qed.autoe.calibrated.parity import _model_metadata

    artifact = experiment.artifact
    validate_artifact(artifact)
    if artifact["implementation_sha256"] != _implementation_identity() or artifact[
        "judge"
    ] != qed._judge_identity(_model_metadata(llm_config)):
        msg = "Resolution implementation or model configuration changed; rebuild the experiment."
        raise ValueError(msg)
    pairs: dict[str, list[qed.AnswerItem]] = defaultdict(list)
    for item in targets:
        pairs[item.question_id].append(item)
    conditions = {item.condition for item in targets}
    reference_ids = {item["question_id"] for item in artifact["items"].values()}
    if (
        not targets
        or not level_counts
        or len(set(level_counts)) != len(level_counts)
        or not set(level_counts) <= {5, 10}
        or replicate < 0
        or llm_config.concurrent_requests < 1
        or len({item.id for item in targets}) != len(targets)
        or len(conditions) != 2
        or set(pairs) & reference_ids
        or any(
            len(pair) != 2
            or {item.condition for item in pair} != conditions
            or len({item.question for item in pair}) != 1
            for pair in pairs.values()
        )
    ):
        msg = "Resolution scoring requires unique, paired held-out answers and valid run settings."
        raise ValueError(msg)
    semaphore = asyncio.Semaphore(llm_config.concurrent_requests)
    records: list[dict[str, Any]] = []
    for level_count in level_counts:
        for name, scale in artifact["scales"].items():
            directory = (
                output_dir / f"levels-{level_count}" / content_fingerprint(name)[:16]
            )
            key = f"replicate-{replicate}.json"
            run = CalibratedRunState(
                FileStorage(base_dir=str(directory)),
                key,
                {
                    "experiment_sha256": artifact["artifact_sha256"],
                    "question_set": question_set,
                    "levels": level_count,
                    "criterion": name,
                    "replicate": replicate,
                    "targets": [item.model_dump() for item in targets],
                },
            )
            await run.open(resume=(directory / key).exists())
            criterion = Criteria.model_validate(scale["criterion"])
            sets = scale[str(level_count)]["exemplar_sets"]

            async def score_target(
                target: qed.AnswerItem,
                *,
                sets: dict[str, dict[str, str]] = sets,
                criterion: Criteria = criterion,
                level_count: int = level_count,
                run: CalibratedRunState = run,
                name: str = name,
            ) -> dict[str, Any]:
                passes, fingerprints, seconds = [], [], 0.0
                for pass_index, percentile in enumerate(_PERCENTILES, 1):
                    exemplars = {
                        int(level): qed.AnswerItem.model_validate(
                            artifact["items"][item_id]
                        )
                        for level, item_id in sets[str(percentile)].items()
                    }
                    messages = (
                        qed._exemplar_messages(target, exemplars, criterion)
                        if level_count == 5
                        else _messages(target, exemplars, criterion)
                    )
                    fingerprint = content_fingerprint({
                        "messages": messages,
                        "response_schema": qed.AbsoluteScoreLLMResponse.model_json_schema(),
                        "judge": artifact["judge"],
                    })
                    request = {
                        "item_id": target.id,
                        "pass_index": pass_index,
                        "percentile": percentile,
                        "request_sha256": fingerprint,
                    }
                    saved = run.get(request)
                    if saved is None:
                        async with semaphore:
                            start = time.perf_counter()
                            response = (
                                await qed._score_one_pass_impl(
                                    llm,
                                    llm_config,
                                    target,
                                    exemplars,
                                    criterion,
                                )
                                if level_count == 5
                                else await _score_ten(llm, llm_config, messages)
                            )
                            saved = {
                                "response": response.model_dump(),
                                "elapsed_seconds": time.perf_counter() - start,
                            }
                            await run.record(request, saved)
                        if complete_callback:
                            complete_callback(
                                f"{question_set}/levels-{level_count}/{name}/r{replicate}"
                            )
                    validator = (
                        qed.AbsoluteScoreResponse
                        if level_count == 5
                        else TenLevelScoreResponse
                    )
                    result = validator.model_validate(saved["response"]).model_dump()
                    seconds += saved["elapsed_seconds"]
                    passes.append({
                        "pass_index": pass_index,
                        "percentile": percentile,
                        "result": result,
                    })
                    fingerprints.append(fingerprint)
                return {
                    **qed.aggregate_passes(target.id, name, passes, 3),
                    "item_id": target.id,
                    "question_id": target.question_id,
                    "condition": target.condition,
                    "question_set": question_set,
                    "level_count": level_count,
                    "replicate": replicate,
                    "request_sha256": content_fingerprint(fingerprints),
                    "scoring_seconds": seconds,
                }

            results = await asyncio.gather(
                *(score_target(target) for target in targets),
                return_exceptions=True,
            )
            completed = []
            for result in results:
                if isinstance(result, BaseException):
                    raise result
                completed.append(result)
            await run.finish(completed)
            records.extend(completed)
    return records


def analyze_resolution(
    records: pd.DataFrame, conditions: tuple[str, str]
) -> dict[str, pd.DataFrame]:
    """Compare matched question outcomes per criterion and overall, not raw scales."""
    base = records.loc[records["replicate"] == 0]
    if (
        set(base.level_count) != {5, 10}
        or conditions[0] == conditions[1]
        or set(base.condition) != set(conditions)
        or len(set(base.question_set)) != 1
    ):
        msg = "Resolution analysis requires one dataset, both scales, and both conditions."
        raise ValueError(msg)
    pivot = base.pivot(  # ruff: ignore[pandas-use-of-dot-pivot-or-unstack] - duplicate observations must fail
        index=["question_id", "criteria"],
        columns=["level_count", "condition"],
        values="level",
    )
    if set(pivot.columns) != set(product((5, 10), conditions)):
        msg = "Missing scale/condition combinations."
        raise ValueError(msg)
    criteria_count = base.criteria.nunique()
    margins = pd.DataFrame({
        count: pivot[(count, conditions[1])] - pivot[(count, conditions[0])]
        for count in (5, 10)
    })
    scopes = {
        name: margins.xs(name, level="criteria")
        for name in sorted(base.criteria.unique())
    }
    groups = margins.groupby("question_id")
    scopes["overall"] = pd.DataFrame(groups.mean()).where(
        groups.count() == criteria_count
    )
    summaries, contrasts, directions = [], [], []
    rng = np.random.default_rng(42)
    for scope, frame in scopes.items():
        common = frame.dropna()
        if common.empty:
            msg = f"No matched complete questions for {scope}."
            raise ValueError(msg)
        for count in (5, 10):
            values = common[count]
            wins, ties, losses = [
                int(x.sum()) for x in (values > 0, values == 0, values < 0)
            ]
            summaries.append({
                "criteria": scope,
                "level_count": count,
                "questions": len(common),
                "excluded_missing": len(frame) - len(common),
                "b200_wins": wins,
                "ties": ties,
                "b50_wins": losses,
                "sign_p_greater": binomtest(
                    wins, wins + losses, alternative="greater"
                ).pvalue
                if wins + losses
                else float("nan"),
                "mean_normalized_margin": values.mean() / (count - 1),
            })
        five, ten = common[5] > 0, common[10] > 0
        delta = ten.astype(int) - five.astype(int)
        boot = rng.choice(
            delta.to_numpy(), size=(10_000, len(delta)), replace=True
        ).mean(axis=1)
        n_five, n_ten = int((five & ~ten).sum()), int((ten & ~five).sum())
        contrasts.append({
            "criteria": scope,
            "questions": len(common),
            "b200_win_rate_difference_10_minus_5": delta.mean(),
            "ci_low": np.quantile(boot, 0.025),
            "ci_high": np.quantile(boot, 0.975),
            "tie_rate_difference_10_minus_5": (common[10] == 0).mean()
            - (common[5] == 0).mean(),
            "paired_p_two_sided": binomtest(n_ten, n_five + n_ten).pvalue
            if n_five + n_ten
            else 1.0,
            "direction_agreement": (np.sign(common[5]) == np.sign(common[10])).mean(),
        })
        directions.extend(
            {
                "question_id": qid,
                "criteria": scope,
                "levels_5_margin": row[5],
                "levels_10_margin": row[10],
            }
            for qid, row in common.iterrows()
        )
    contrast_frame = pd.DataFrame(contrasts)
    contrast_frame["paired_p_holm"] = multipletests(
        contrast_frame.paired_p_two_sided,
        method="holm",
    )[1]
    return {
        "summary": pd.DataFrame(summaries),
        "contrasts": contrast_frame,
        "directions": pd.DataFrame(directions),
    }


def analyze_resolution_repeats(
    records: pd.DataFrame, conditions: tuple[str, str]
) -> pd.DataFrame:
    """Report within-scale exact agreement on identical repeated requests."""
    if conditions[0] == conditions[1] or set(records.condition) != set(conditions):
        msg = "Resolution repeats require both distinct conditions."
        raise ValueError(msg)
    keys = ["level_count", "question_id", "condition", "criteria"]
    if records.duplicated([*keys, "replicate"]).any():
        msg = "Duplicate resolution repeat observations."
        raise ValueError(msg)
    baseline = records.loc[records.replicate == 0].set_index(keys)
    rows = []
    for replicate in sorted(set(records.replicate) - {0}):
        repeated = records.loc[records.replicate == replicate].set_index(keys)
        if not repeated.index.isin(baseline.index).all():
            msg = "A repeated request has no baseline."
            raise ValueError(msg)
        paired = baseline.loc[repeated.index].join(
            repeated,
            lsuffix="_base",
            rsuffix="_repeat",
            validate="one_to_one",
        )
        if not (paired.request_sha256_base == paired.request_sha256_repeat).all():
            msg = "Repeat requests differ from baseline."
            raise ValueError(msg)
        for (count, criterion), frame in paired.groupby(
            level=["level_count", "criteria"]
        ):
            valid = frame.level_base.notna() & frame.level_repeat.notna()
            rows.append({
                "level_count": count,
                "criteria": criterion,
                "replicate": replicate,
                "unit": "answer_criterion",
                "answer_pairs": int(valid.sum()),
                "excluded_missing": int((~valid).sum()),
                "exact_level_agreement": (
                    frame.loc[valid, "level_base"] == frame.loc[valid, "level_repeat"]
                ).mean(),
                "mean_absolute_normalized_change": (
                    frame.loc[valid, "level_base"] - frame.loc[valid, "level_repeat"]
                )
                .abs()
                .mean()
                / (count - 1),
                "status_agreement": (frame.status_base == frame.status_repeat).mean(),
            })
        for count, frame in paired.groupby(level="level_count"):
            levels = frame.reset_index().pivot(  # ruff: ignore[pandas-use-of-dot-pivot-or-unstack] - reject duplicate answer pairs
                index=["question_id", "criteria"],
                columns="condition",
                values=["level_base", "level_repeat"],
            )
            margins = pd.DataFrame({
                label: levels[(f"level_{label}", conditions[1])]
                - levels[(f"level_{label}", conditions[0])]
                for label in ("base", "repeat")
            })
            scopes = {
                name: margins.xs(name, level="criteria")
                for name in sorted(records.criteria.unique())
            }
            grouped = margins.groupby("question_id")
            scopes["overall"] = pd.DataFrame(grouped.mean()).where(
                grouped.count() == records.criteria.nunique()
            )
            for name, directions in scopes.items():
                complete = directions.dropna()
                rows.append({
                    "level_count": count,
                    "criteria": name,
                    "replicate": replicate,
                    "unit": "question_direction",
                    "questions": len(complete),
                    "excluded_missing": len(directions) - len(complete),
                    "exact_direction_agreement": (
                        np.sign(complete["base"]) == np.sign(complete["repeat"])
                    ).mean(),
                })
    return pd.DataFrame(rows)
