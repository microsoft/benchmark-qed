# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Offline implementation parity and a frozen-calibration, crossed-prompt study."""

# ruff: file-ignore[private-member-access] - differential checks intentionally exercise both implementations

from __future__ import annotations

import asyncio
import importlib
import json
import operator
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
from graphrag_storage.file_storage import FileStorage
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

from benchmark_qed.autoe.calibrated import scoring as qed
from benchmark_qed.autoe.calibrated.cache import build_cache_metadata
from benchmark_qed.autoe.calibrated.document_ranking import _ExemplarResponse, _Judge
from benchmark_qed.autoe.calibrated.state import CalibratedRunState, content_fingerprint
from benchmark_qed.config.model.score import Criteria

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from graphrag_llm.completion import LLMCompletion

    from benchmark_qed.config.llm_config import LLMConfig

ExemplarSets = dict[int, dict[int, qed.AnswerItem]]
ARMS = {
    "A": ("absolute", "absolute"),
    "B": ("absolute", "document"),
    "C": ("document", "absolute"),
    "D": ("document", "document"),
}
_PERCENTILES = (50, 75, 25)
_CONSENSUS_FIELDS = (
    "status",
    "level",
    "confidence",
    "confidence_score",
    "is_borderline",
    "votes",
    "vote_agreement",
    "evidence",
)


@dataclass(frozen=True)
class FrozenExperiment:
    """Two audited rulers; loading and scoring never mutate either calibration."""

    criteria: dict[str, Criteria]
    exemplars: dict[str, dict[str, ExemplarSets]]
    reference_question_ids: frozenset[str]
    provenance: dict[str, Any]
    parity: list[dict[str, Any]]


def _implementation_identity() -> dict[str, str]:
    backend = importlib.import_module("generic_elo_ranking")
    if backend.__file__ is None:
        msg = "The external ranking implementation must have inspectable source."
        raise ValueError(msg)
    return {
        "external_sha256": content_fingerprint({
            path.name: path.read_text(encoding="utf-8")
            for path in sorted(Path(backend.__file__).parent.glob("*.py"))
        }),
        "qed_sha256": content_fingerprint({
            path.name: path.read_text(encoding="utf-8")
            for path in (
                Path(qed.__file__),
                Path(__file__).with_name("document_ranking.py"),
                Path(__file__),
            )
        }),
    }


def _model_metadata(config: LLMConfig) -> dict[str, Any]:
    return build_cache_metadata(
        model=config.model,
        llm_provider=str(config.llm_provider),
        init_args=config.init_args,
        call_args=config.call_args,
        custom_providers=[
            provider.model_dump(mode="json") for provider in config.custom_providers
        ],
    )


def _check(
    checks: list[dict[str, Any]],
    criterion: str,
    stage: str,
    matches: bool,
    observations: int,
) -> None:
    if not matches:
        msg = f"Offline parity failed for {criterion}: {stage}."
        raise ValueError(msg)
    checks.append({
        "criteria": criterion,
        "stage": stage,
        "observations": observations,
        "status": "pass",
    })


def _consensus_parity(target_id: str, passes: list[dict[str, Any]]) -> bool:
    voting = importlib.import_module("generic_elo_ranking.wiki_corpus")
    absolute = qed.aggregate_passes(target_id, "parity", passes, 3)
    document = voting._aggregate_unseen_passes(target_id, passes, 3)
    fields = (
        (
            *_CONSENSUS_FIELDS,
            "closest_level",
            "second_closest_level",
            "midpoint_relation",
        )
        if absolute["status"] == "ok"
        else _CONSENSUS_FIELDS
    )
    return all(absolute[key] == document[key] for key in fields)


def load_frozen_experiment(
    calibration: dict[str, Any], document_state_dir: Path
) -> FrozenExperiment:
    """Replay and compare both implementations before exposing frozen exemplars.

    Existing independent runs remain unchanged. Parity uses each run's exact
    IDs/order/judgments, rather than expecting independently judged runs to agree.
    """
    backend = importlib.import_module("generic_elo_ranking")
    voting = importlib.import_module("generic_elo_ranking.wiki_corpus")
    provider = importlib.import_module("generic_elo_ranking.openai_judge")
    qed._validate_calibration(calibration, calibration["manifest"]["judge"])
    identity = _implementation_identity()
    policy = calibration["policy"]
    checks: list[dict[str, Any]] = []
    exemplars: dict[str, dict[str, ExemplarSets]] = {"absolute": {}, "document": {}}
    references = {
        item["id"]: qed.AnswerItem.model_validate(item)
        for item in calibration["manifest"]["items"]
    }
    expected_payloads = Counter(
        content_fingerprint({"question": item.question, "answer": item.answer})
        for item in references.values()
    )
    provenance: dict[str, Any] = {
        "absolute_sha256": calibration["artifact_sha256"],
        "judge": calibration["manifest"]["judge"],
        "implementations": identity,
        "document_states": {},
    }
    for name, scale in calibration["scales"].items():
        path = (
            document_state_dir / content_fingerprint(name)[:16] / "reference_state.json"
        )
        state = json.loads(path.read_text(encoding="utf-8"))
        manifest = state["manifest"]
        engine = importlib.import_module("generic_elo_ranking.engine")
        dimension = manifest["dimension"]
        if (
            state.get("complete") is not True
            or state.get("manifest_sha256") != engine._canonical_hash(manifest)
            or dimension["id"] != name
            or dimension["name"] != scale["criterion"]["name"]
            or dimension["description"]
            != scale["criterion"]["description"]
            + "\nEvaluate each answer against its own question in the payload."
            or manifest["scheduling"] != policy
            or manifest["elo"]
            != {
                "initial_rating": policy["initial_rating"],
                "k_factor": policy["k_factor"],
            }
            or manifest["judge"]["implementation_sha256"] != identity["external_sha256"]
            or any(
                manifest["judge"][key] != calibration["manifest"]["judge"][key]
                for key in ("model", "llm_provider")
            )
            or Counter(
                content_fingerprint(item["payload"]) for item in manifest["items"]
            )
            != expected_payloads
        ):
            msg = (
                f"External reference provenance does not match the experiment: {name}."
            )
            raise ValueError(msg)
        if (
            provenance.setdefault("document_judge", manifest["judge"])
            != manifest["judge"]
        ):
            msg = "External calibrations used different judge configurations."
            raise ValueError(msg)
        provenance["document_states"][name] = content_fingerprint(state)
        source_items = {
            item["id"]: backend.Item.from_dict(item) for item in manifest["items"]
        }
        exemplars["absolute"][name] = {
            percentile: {
                int(level): references[item_id]
                for level, item_id in scale["exemplar_sets"][str(percentile)].items()
            }
            for percentile in _PERCENTILES
        }
        selected = voting._select_percentile_exemplars(
            state, list(source_items.values())
        )
        exemplars["document"][name] = {
            percentile: {
                level: qed.AnswerItem(
                    id=item.id,
                    condition="reference",
                    question_id="reference",
                    question=item.payload["question"],
                    answer=item.payload["answer"],
                )
                for level, item in members.items()
            }
            for percentile, members in selected.items()
        }
        sources = {
            "absolute": (
                list(references),
                scale["judgments"],
                scale["ratings"],
                scale["levels"],
            ),
            "document": (
                list(source_items),
                state["judgments"],
                state["ratings"],
                state["derived"]["levels"],
            ),
        }
        for source, (ids, judgments, saved_ratings, saved_levels) in sources.items():
            initial = qed.schedule_batches(
                ids,
                max_batch_size=policy["max_batch_size"],
                appearances=policy["appearances"],
                seed=policy["seed"],
            )
            external_initial = backend.schedule_batches(
                [backend.Item(item_id, item_id, {}) for item_id in ids],
                max_batch_size=policy["max_batch_size"],
                appearances=policy["appearances"],
                seed=policy["seed"],
            )
            _check(
                checks,
                name,
                f"{source}: scheduling",
                initial == [list(batch.item_ids) for batch in external_initial],
                len(initial),
            )
            left = dict.fromkeys(ids, float(policy["initial_rating"]))
            right = left.copy()
            if source == "document":
                batches = [backend.Batch.from_dict(batch) for batch in state["batches"]]
                ordered = sorted(
                    batches,
                    key=lambda batch: (batch.phase_order, batch.order, batch.id),
                )
                by_batch = {result["batch_id"]: result for result in judgments}
                if len(by_batch) != len(judgments) or len(by_batch) != len(ordered):
                    msg = f"External reference judgments are missing or duplicated: {name}."
                    raise ValueError(msg)
                ordered_judgments = []
                for batch in ordered:
                    result = backend.BatchResult.from_dict(by_batch[batch.id])
                    backend.validate_batch_result(batch, result)
                    ordered_judgments.append({
                        "batch": list(batch.item_ids),
                        "ranking": list(result.ranking),
                        "phase": batch.phase,
                    })
            else:
                ordered_judgments = judgments
            actual_initial = [
                judgment["batch"]
                for judgment in ordered_judgments
                if judgment["phase"] == "initial"
            ]
            _check(
                checks,
                name,
                f"{source}: saved batch order",
                actual_initial == initial,
                len(initial),
            )
            for judgment in ordered_judgments:
                qed._apply_ranking(
                    left, judgment["ranking"], k_factor=policy["k_factor"]
                )
                backend.apply_ranking(
                    right, judgment["ranking"], k_factor=policy["k_factor"]
                )
            _check(
                checks,
                name,
                f"{source}: Elo replay",
                left == right == saved_ratings,
                len(ids),
            )
            initial_ratings = dict.fromkeys(ids, float(policy["initial_rating"]))
            for judgment in ordered_judgments:
                if judgment["phase"] == "initial":
                    qed._apply_ranking(
                        initial_ratings,
                        judgment["ranking"],
                        k_factor=policy["k_factor"],
                    )
            refinement = qed.build_refinement_batches(
                initial_ratings, max_batches=policy["refinement_batches"]
            )
            external_refinement = backend.build_refinement_batches(
                initial_ratings,
                max_batch_size=policy["max_batch_size"],
                max_batches=policy["refinement_batches"],
            )
            actual_refinement = [
                judgment["batch"]
                for judgment in ordered_judgments
                if judgment["phase"] == "refinement"
            ]
            _check(
                checks,
                name,
                f"{source}: refinement",
                refinement
                == [list(batch.item_ids) for batch in external_refinement]
                == actual_refinement,
                len(refinement),
            )
            _check(
                checks,
                name,
                f"{source}: levels",
                qed.map_ratings_to_levels(left)
                == backend.map_ratings_to_levels(right)
                == saved_levels,
                len(ids),
            )
            expected = qed.select_percentile_exemplars(left, saved_levels)
            external = voting._select_percentile_exemplars(
                {"ratings": right, "derived": {"levels": saved_levels}},
                [backend.Item(item_id, item_id, {}) for item_id in ids],
            )
            _check(
                checks,
                name,
                f"{source}: exemplars",
                expected
                == {
                    str(p): {str(level): item.id for level, item in members.items()}
                    for p, members in external.items()
                },
                15,
            )

        checkpoint = json.loads(
            path.with_name("scores.json").read_text(encoding="utf-8")
        )
        contents = {
            key: value for key, value in checkpoint.items() if key != "state_sha256"
        }
        score_manifest = checkpoint["manifest"]
        if (
            checkpoint.get("complete") is not True
            or checkpoint.get("state_sha256") != content_fingerprint(contents)
            or checkpoint.get("manifest_sha256") != content_fingerprint(score_manifest)
            or score_manifest["reference_sha256"] != content_fingerprint(state)
        ):
            msg = f"Target-pass checkpoint is incomplete or modified: {name}."
            raise ValueError(msg)
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in checkpoint["records"].values():
            request, result = record["request"], record["result"]
            parsed = provider._parse_exemplar_score(
                json.dumps(result), request["target_id"]
            )
            normalized = parsed.to_dict()
            normalized.pop("target_id")
            qed.AbsoluteScoreResponse.model_validate(normalized)
            grouped[request["target_id"]].append({**request, "result": normalized})
        expected_targets = {
            f"target-{index:04d}"
            for index in range(1, len(score_manifest["targets"]) + 1)
        }
        complete = set(grouped) == expected_targets and all(
            sorted((record["pass_index"], record["percentile"]) for record in passes)
            == [(1, 50), (2, 75), (3, 25)]
            for passes in grouped.values()
        )
        _check(checks, name, "saved pass coverage", complete, len(grouped) * 3)
        _check(
            checks,
            name,
            "saved pass aggregation",
            all(
                _consensus_parity(
                    target, sorted(passes, key=operator.itemgetter("pass_index"))
                )
                for target, passes in grouped.items()
            ),
            len(grouped),
        )
    for votes in product((None, 1, 2, 3, 4, 5), repeat=3):
        passes = []
        for index, level in enumerate(votes):
            result = {
                "status": "ok" if level is not None else "insufficient_evidence",
                "level": level,
                "confidence": "medium" if level is not None else "n/a",
                "closest_level": level,
                "second_closest_level": (level + 1 if level < 5 else 4)
                if level is not None
                else None,
                "midpoint_relation": "similar"
                if level is not None
                else "insufficient_evidence",
                "is_borderline": False,
                "evidence": ["Parity fixture."],
                "rationale": "Parity fixture.",
            }
            passes.append({
                "pass_index": index + 1,
                "percentile": _PERCENTILES[index],
                "result": result,
            })
        _check(
            checks,
            "all",
            f"vote pattern {votes}",
            _consensus_parity("target", passes),
            1,
        )
    return FrozenExperiment(
        criteria={
            name: Criteria.model_validate(scale["criterion"])
            for name, scale in calibration["scales"].items()
        },
        exemplars=exemplars,
        reference_question_ids=frozenset(
            item.question_id for item in references.values()
        ),
        provenance=provenance,
        parity=checks,
    )


async def score_frozen_factorial(
    *,
    llm: LLMCompletion,
    llm_config: LLMConfig,
    experiment: FrozenExperiment,
    targets: Sequence[qed.AnswerItem],
    output_dir: Path,
    question_set: str,
    replicate: int = 0,
    complete_callback: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Score all four arms without calibration calls or cross-replicate cache reuse."""
    if (
        not targets
        or replicate < 0
        or llm_config.concurrent_requests < 1
        or len({target.id for target in targets}) != len(targets)
        or len({(target.question_id, target.condition) for target in targets})
        != len(targets)
        or {target.question_id for target in targets}
        & experiment.reference_question_ids
    ):
        msg = "Invalid factorial targets, replicate, concurrency, or calibration-question overlap."
        raise ValueError(msg)
    paired_targets: dict[str, list[qed.AnswerItem]] = defaultdict(list)
    for target in targets:
        paired_targets[target.question_id].append(target)
    conditions = {target.condition for target in targets}
    if len(conditions) != 2 or any(
        {target.condition for target in pair} != conditions
        or len({target.question for target in pair}) != 1
        for pair in paired_targets.values()
    ):
        msg = "Every factorial question must have the same two conditions and question text."
        raise ValueError(msg)
    metadata = _model_metadata(llm_config)
    if (
        qed._judge_identity(metadata) != experiment.provenance["judge"]
        or content_fingerprint(metadata)
        != experiment.provenance["document_judge"]["configuration_sha256"]
        or _implementation_identity() != experiment.provenance["implementations"]
    ):
        msg = "Factorial model configuration or implementation changed after the parity gate."
        raise ValueError(msg)
    backend = importlib.import_module("generic_elo_ranking")
    provider = importlib.import_module("generic_elo_ranking.openai_judge")
    judge = _Judge(
        llm, llm_config, metadata, provider, asyncio.get_running_loop(), None
    )
    semaphore = asyncio.Semaphore(llm_config.concurrent_requests)
    records: list[dict[str, Any]] = []
    for arm, (calibration_name, protocol) in ARMS.items():
        for criterion_name, criterion in experiment.criteria.items():
            directory = output_dir / arm / content_fingerprint(criterion_name)[:16]
            key = f"replicate-{replicate}.json"
            sets = experiment.exemplars[calibration_name][criterion_name]
            manifest = {
                "method": "frozen-factorial-v1",
                "question_set": question_set,
                "arm": arm,
                "calibration": calibration_name,
                "protocol": protocol,
                "replicate": replicate,
                "provenance": experiment.provenance,
                "targets": [target.model_dump() for target in targets],
                "criteria": criterion.model_dump(),
                "exemplars": {
                    str(p): {
                        str(level): item.model_dump() for level, item in members.items()
                    }
                    for p, members in sets.items()
                },
            }
            run = CalibratedRunState(
                FileStorage(base_dir=str(directory)), key, manifest
            )
            await run.open(resume=(directory / key).exists())
            dimension = backend.Dimension(
                criterion.name,
                criterion.name,
                criterion.description
                + "\nEvaluate each answer against its own question in the payload.",
            )

            def document_item(item: qed.AnswerItem, alias: str) -> Any:
                return backend.Item(
                    alias, alias, {"question": item.question, "answer": item.answer}
                )

            async def score_target(
                target: qed.AnswerItem,
                *,
                run: CalibratedRunState = run,
                sets: ExemplarSets = sets,
                criterion: Criteria = criterion,
                dimension: Any = dimension,
                arm: str = arm,
                protocol: str = protocol,
                calibration_name: str = calibration_name,
            ) -> dict[str, Any]:
                passes, fingerprints = [], []
                for pass_index, percentile in enumerate(_PERCENTILES, 1):
                    members = sets[percentile]
                    doc_target = document_item(target, "target")
                    doc_members = {
                        level: document_item(item, f"level-{level}")
                        for level, item in members.items()
                    }
                    messages = (
                        qed._exemplar_messages(target, members, criterion)
                        if protocol == "absolute"
                        else provider._exemplar_messages(
                            doc_target, doc_members, dimension
                        )
                    )
                    schema = (
                        qed.AbsoluteScoreLLMResponse
                        if protocol == "absolute"
                        else _ExemplarResponse
                    )
                    fingerprint = content_fingerprint({
                        "messages": messages,
                        "response_schema": schema.model_json_schema(),
                        "configuration": metadata,
                    })
                    request = {
                        "item_id": target.id,
                        "pass_index": pass_index,
                        "percentile": percentile,
                        "request_sha256": fingerprint,
                    }
                    result = run.get(request)
                    if result is None:
                        async with semaphore:
                            if protocol == "absolute":
                                result = (
                                    await qed._score_one_pass_impl(
                                        llm, llm_config, target, members, criterion
                                    )
                                ).model_dump()
                            else:
                                result = await judge.score(
                                    doc_target, doc_members, dimension
                                )
                                result.pop("target_id")
                        await run.record(request, result)
                        if complete_callback is not None:
                            complete_callback(
                                f"{question_set}/{arm}/{criterion.name}/r{replicate}"
                            )
                    normalized = qed.AbsoluteScoreResponse.model_validate(
                        result
                    ).model_dump()
                    passes.append({
                        "pass_index": pass_index,
                        "percentile": percentile,
                        "result": normalized,
                    })
                    fingerprints.append(fingerprint)
                if not _consensus_parity(target.id, passes):
                    msg = (
                        "The two implementations disagree on identical pass responses."
                    )
                    raise ValueError(msg)
                return {
                    **qed.aggregate_passes(target.id, criterion.name, passes, 3),
                    "item_id": target.id,
                    "question_id": target.question_id,
                    "condition": target.condition,
                    "question_set": question_set,
                    "arm": arm,
                    "calibration": calibration_name,
                    "protocol": protocol,
                    "replicate": replicate,
                    "request_sha256": content_fingerprint(fingerprints),
                }

            results = await asyncio.gather(
                *(score_target(target) for target in targets), return_exceptions=True
            )
            completed = []
            for result in results:
                if isinstance(result, BaseException):
                    raise result
                completed.append(result)
            await run.finish(completed)
            records.extend(completed)
    return records


def select_repeatability_questions(
    baseline: pd.DataFrame, per_stratum: int = 2, seed: int = 42
) -> pd.DataFrame:
    """Prespecify a small stratified subset using the earlier, independent experiment."""
    if per_stratum < 1 or baseline["question_id"].duplicated().any():
        msg = "Repeatability selection requires positive strata sizes and unique question IDs."
        raise ValueError(msg)
    selected = []
    for row in baseline.to_dict("records"):
        left, right = row["absolute_preference"], row["document_ranking_preference"]
        if pd.isna(left) or pd.isna(right):
            continue
        stratum = (
            "agreement"
            if left == right
            else "reversal"
            if left * right < 0
            else "tie_difference"
        )
        selected.append({
            "question_id": row["question_id"],
            "stratum": stratum,
            "selection_key": content_fingerprint([seed, row["question_id"]]),
        })
    frame = pd.DataFrame(selected)
    if frame.empty:
        msg = "No comparable prior questions are available for repeatability selection."
        raise ValueError(msg)
    return (
        frame
        .sort_values("selection_key")
        .groupby("stratum", sort=True)
        .head(per_stratum)
        .drop(columns="selection_key")
        .reset_index(drop=True)
    )


def _interval(values: np.ndarray, seed: int = 42) -> tuple[float, float]:
    if not len(values):
        msg = "A bootstrap interval requires comparable questions."
        raise ValueError(msg)
    samples = (
        np.random
        .default_rng(seed)
        .choice(values, size=(10_000, len(values)), replace=True)
        .mean(axis=1)
    )
    bounds = np.quantile(samples, [0.025, 0.975])
    return float(bounds[0]), float(bounds[1])


def _direction_record(label: str, margins: pd.Series) -> dict[str, Any]:
    values = margins.dropna()
    wins, losses = int((values > 0).sum()), int((values < 0).sum())
    return {
        "arm": label,
        "questions": len(values),
        "excluded_missing": len(margins) - len(values),
        "b200_wins": wins,
        "ties": int((values == 0).sum()),
        "b50_wins": losses,
        "sign_p_greater": binomtest(wins, wins + losses, alternative="greater").pvalue
        if wins + losses
        else float("nan"),
        "sign_p_two_sided": binomtest(wins, wins + losses).pvalue
        if wins + losses
        else float("nan"),
    }


def analyze_factorial(
    records: pd.DataFrame, conditions: tuple[str, str]
) -> dict[str, pd.DataFrame]:
    """Use complete question-level pairs; never treat passes or criteria as samples."""
    base = records.loc[records["replicate"] == 0]
    if (
        conditions[0] == conditions[1]
        or set(base["arm"]) != set(ARMS)
        or len(set(base["question_set"])) != 1
    ):
        msg = "Factorial analysis requires all four arms from one question set."
        raise ValueError(msg)
    levels = base.pivot(  # ruff: ignore[pandas-use-of-dot-pivot-or-unstack] - reject duplicate observations
        index=["question_id", "criteria"], columns=["arm", "condition"], values="level"
    )
    if set(levels.columns) != set(product(ARMS, conditions)):
        msg = "Factorial records do not contain the expected arms and conditions."
        raise ValueError(msg)
    criteria_count = base["criteria"].nunique()
    ids = sorted(base["question_id"].unique())
    directions = pd.DataFrame(index=pd.Index(ids, name="question_id"))
    criterion_rows = []
    for arm in ARMS:
        margin = levels[(arm, conditions[1])] - levels[(arm, conditions[0])]
        criterion_rows.extend(
            {
                "criteria": name,
                **_direction_record(
                    arm, margin.xs(name, level="criteria").reindex(ids)
                ),
            }
            for name in sorted(base["criteria"].unique())
        )
        grouped = margin.groupby("question_id")
        overall = grouped.mean()
        overall.loc[grouped.count() != criteria_count] = float("nan")
        directions[arm] = overall
    summary = pd.DataFrame([
        _direction_record(arm, cast(pd.Series, directions[arm])) for arm in ARMS
    ])
    common = directions.dropna()
    if common.empty:
        msg = "No questions have complete scores across the four arms."
        raise ValueError(msg)
    common_summary = pd.DataFrame([
        _direction_record(arm, cast(pd.Series, common[arm])) for arm in ARMS
    ])
    for column in ("sign_p_greater", "sign_p_two_sided"):
        values = cast(pd.Series, common_summary[column])
        valid = values.notna()
        common_summary.loc[valid, f"{column}_holm"] = (
            multipletests(values[valid], method="holm")[1] if valid.any() else []
        )
    contrasts, agreements = [], []
    contrast_names = {
        ("A", "B"): "prompt_with_absolute_ruler",
        ("C", "D"): "prompt_with_document_ruler",
        ("A", "C"): "calibration_with_absolute_prompt",
        ("B", "D"): "calibration_with_document_prompt",
    }
    for left, right in combinations(ARMS, 2):
        a, b = np.sign(common[left].to_numpy()), np.sign(common[right].to_numpy())
        delta = (b > 0).astype(float) - (a > 0).astype(float)
        lower, upper = _interval(delta)
        discordant = int((delta != 0).sum())
        contrasts.append({
            "contrast": contrast_names.get((left, right), f"{right}_minus_{left}"),
            "left": left,
            "right": right,
            "questions": len(common),
            "b200_win_rate_difference": float(delta.mean()),
            "ci_low": lower,
            "ci_high": upper,
            "paired_p_two_sided": binomtest(int((delta > 0).sum()), discordant).pvalue
            if discordant
            else 1.0,
        })
        agreements.append({
            "left": left,
            "right": right,
            "questions": len(common),
            "exact_direction_agreement": float((a == b).mean()),
            "winner_reversals": int((a * b < 0).sum()),
            "tie_differences": int(((a != b) & (a * b == 0)).sum()),
        })
    wins = (common > 0).astype(float)
    interaction = (wins["D"] - wins["C"]) - (wins["B"] - wins["A"])
    lower, upper = _interval(interaction.to_numpy())
    interaction_frame = pd.DataFrame([
        {
            "contrast": "(D-C)-(B-A)",
            "questions": len(common),
            "win_rate_interaction": interaction.mean(),
            "ci_low": lower,
            "ci_high": upper,
        }
    ])
    contrasts_frame = pd.DataFrame(contrasts)
    contrasts_frame["paired_p_holm"] = multipletests(
        contrasts_frame["paired_p_two_sided"], method="holm"
    )[1]
    paired_levels = levels.dropna()
    statuses = base.pivot(  # ruff: ignore[pandas-use-of-dot-pivot-or-unstack] - reject duplicate observations
        index=["question_id", "criteria"], columns=["arm", "condition"], values="status"
    )
    score_agreements = []
    for left, right in combinations(ARMS, 2):
        a, b = paired_levels[left], paired_levels[right]
        left_status, right_status = statuses[left], statuses[right]
        score_agreements.append({
            "left": left,
            "right": right,
            "answer_criterion_pairs": int(a.size),
            "exact_level_agreement": float((a == b).to_numpy().mean()),
            "mean_absolute_level_difference": float(abs(a - b).to_numpy().mean()),
            "status_agreement": float((left_status == right_status).to_numpy().mean()),
            "left_insufficient_evidence": int(
                (left_status == "insufficient_evidence").to_numpy().sum()
            ),
            "right_insufficient_evidence": int(
                (right_status == "insufficient_evidence").to_numpy().sum()
            ),
        })
    return {
        "directions": directions.reset_index(),
        "summary": summary,
        "common_summary": common_summary,
        "criteria": pd.DataFrame(criterion_rows),
        "contrasts": contrasts_frame,
        "interaction": interaction_frame,
        "direction_agreement": pd.DataFrame(agreements),
        "level_agreement": pd.DataFrame(score_agreements),
    }


def analyze_repeatability(
    records: pd.DataFrame, conditions: tuple[str, str]
) -> pd.DataFrame:
    """Describe stratified repeats; observations are not independent population samples."""
    keys = ["arm", "question_id", "condition", "criteria"]
    if records.duplicated([*keys, "replicate"]).any():
        msg = "Duplicate repeatability observations."
        raise ValueError(msg)
    base = records.loc[records["replicate"] == 0].set_index(keys)
    rows = []
    for replicate in sorted(set(records["replicate"]) - {0}):
        repeated = records.loc[records["replicate"] == replicate].set_index(keys)
        paired = base.join(
            repeated,
            how="inner",
            lsuffix="_base",
            rsuffix="_repeat",
            validate="one_to_one",
        )
        if (
            len(paired) != len(repeated)
            or paired.empty
            or not (
                paired["request_sha256_base"] == paired["request_sha256_repeat"]
            ).all()
        ):
            msg = "Repeatability requests differ or lack a baseline; repetitions must be identical."
            raise ValueError(msg)
        for arm, frame in paired.groupby(level="arm"):
            comparable = frame.dropna(subset=["level_base", "level_repeat"])
            rows.append({
                "arm": arm,
                "replicate": replicate,
                "unit": "answer_criterion",
                "observations": len(comparable),
                "excluded_missing": len(frame) - len(comparable),
                "exact_agreement": (
                    comparable["level_base"] == comparable["level_repeat"]
                ).mean(),
                "status_agreement": (
                    frame["status_base"] == frame["status_repeat"]
                ).mean(),
            })
        for arm in ARMS:
            directions = []
            for suffix in ("base", "repeat"):
                levels = paired.xs(arm, level="arm")[f"level_{suffix}"].unstack(  # ruff: ignore[pandas-use-of-dot-pivot-or-unstack] - preserve missing paired levels
                    "condition"
                )
                margin = levels[conditions[1]] - levels[conditions[0]]
                grouped = margin.groupby("question_id")
                overall = grouped.mean()
                overall.loc[grouped.count() != records["criteria"].nunique()] = float(
                    "nan"
                )
                directions.append(overall)
            complete = pd.concat(directions, axis=1, keys=["base", "repeat"]).dropna()
            rows.append({
                "arm": arm,
                "replicate": replicate,
                "unit": "question_direction",
                "observations": len(complete),
                "excluded_missing": len(directions[0]) - len(complete),
                "exact_agreement": (
                    np.sign(complete["base"]) == np.sign(complete["repeat"])
                ).mean(),
            })
    return pd.DataFrame(rows)


def compare_question_sets(
    global_directions: pd.DataFrame, local_directions: pd.DataFrame
) -> pd.DataFrame:
    """Bootstrap the global-minus-local win-rate contrast for independent question sets."""
    if set(global_directions["question_id"]) & set(local_directions["question_id"]):
        msg = "This global/local contrast requires independent question IDs."
        raise ValueError(msg)
    global_complete = global_directions.dropna(subset=list(ARMS))
    local_complete = local_directions.dropna(subset=list(ARMS))
    if global_complete.empty or local_complete.empty:
        msg = "Global/local comparison requires complete questions in both sets."
        raise ValueError(msg)
    rows = []
    for arm in ARMS:
        global_wins = (global_complete[arm] > 0).to_numpy(dtype=float)
        local_wins = (local_complete[arm] > 0).to_numpy(dtype=float)
        rng = np.random.default_rng(42)
        differences = rng.choice(
            global_wins, size=(10_000, len(global_wins)), replace=True
        ).mean(axis=1) - rng.choice(
            local_wins, size=(10_000, len(local_wins)), replace=True
        ).mean(axis=1)
        lower, upper = np.quantile(differences, [0.025, 0.975])
        rows.append({
            "arm": arm,
            "global_questions": len(global_wins),
            "local_questions": len(local_wins),
            "global_minus_local_win_rate": global_wins.mean() - local_wins.mean(),
            "ci_low": lower,
            "ci_high": upper,
        })
    return pd.DataFrame(rows)
