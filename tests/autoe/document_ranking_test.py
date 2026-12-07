# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Offline integration tests for the optional document-ranking comparison."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

from benchmark_qed.autoe.calibrated import scoring as qed
from benchmark_qed.autoe.calibrated.cache import build_cache_metadata
from benchmark_qed.autoe.calibrated.document_ranking import score_document_ranking
from benchmark_qed.autoe.calibrated.parity import (
    analyze_factorial,
    analyze_repeatability,
    compare_question_sets,
    load_frozen_experiment,
    score_frozen_factorial,
    select_repeatability_questions,
)
from benchmark_qed.autoe.calibrated.resolution import (
    TenLevelScoreResponse,
    analyze_resolution,
    analyze_resolution_repeats,
    build_resolution_experiment,
    map_resolution_levels,
    save_resolution_experiment,
    score_resolution,
)
from benchmark_qed.autoe.calibrated.scoring import AnswerItem
from benchmark_qed.autoe.calibrated.state import seal_artifact
from benchmark_qed.config.llm_config import AuthType, LLMConfig
from benchmark_qed.config.model.score import Criteria


@pytest.fixture
def calibration() -> dict[str, Any]:
    pytest.importorskip("generic_elo_ranking")
    items = [
        AnswerItem(
            id=f"revealing-condition:{index}",
            condition="revealing-condition",
            question_id=f"reference-question-{index}",
            question=f"Reference question {index}?",
            answer=str(index),
        )
        for index in range(20)
    ]
    policy = {
        "appearances": 3,
        "max_batch_size": 5,
        "refinement_batches": 2,
        "seed": 42,
        "k_factor": 24.0,
        "initial_rating": 1500.0,
    }
    item_by_id = {item.id: item for item in reversed(items)}
    ratings = dict.fromkeys(item_by_id, 1500.0)
    judgments = []
    for phase in ("initial", "refinement"):
        batches = (
            qed.schedule_batches(list(item_by_id), appearances=3, seed=42)
            if phase == "initial"
            else qed.build_refinement_batches(ratings, max_batches=2)
        )
        for batch in batches:
            ranking = sorted(
                batch, key=lambda item_id: int(item_by_id[item_id].answer), reverse=True
            )
            qed._apply_ranking(ratings, ranking, k_factor=24.0)
            judgments.append({
                "batch_index": len(judgments),
                "phase": phase,
                "batch": batch,
                "ranking": ranking,
                "rationale": "Fixture ranking.",
                "aliases": qed._ranking_aliases([
                    item_by_id[item_id] for item_id in batch
                ]),
            })
    config = LLMConfig(auth_type=AuthType.AzureManagedIdentity)
    metadata = build_cache_metadata(
        model=config.model,
        llm_provider=str(config.llm_provider),
        init_args=config.init_args,
        call_args=config.call_args,
        custom_providers=[],
    )
    criterion = Criteria(name="quality", description="Answer quality.")
    manifest = {
        "items": [item.model_dump() for item in item_by_id.values()],
        "criteria": [criterion.model_dump()],
        "policy": policy,
        "judge": qed._judge_identity(metadata),
    }
    return seal_artifact({
        "schema_version": 2,
        "complete": True,
        "method": "calibrated_absolute",
        "manifest": manifest,
        "manifest_sha256": qed.content_fingerprint(manifest),
        "items": {item.id: item.model_dump() for item in item_by_id.values()},
        "policy": policy,
        "scales": {
            "quality": qed._derive_scale(item_by_id, criterion, policy, judgments)
        },
    })


def _targets() -> list[AnswerItem]:
    return [
        AnswerItem(
            id=f"{condition}:held-out",
            condition=condition,
            question_id="held-out",
            question="Held-out question?",
            answer=answer,
        )
        for condition, answer in [("b50", "2"), ("b200", "4")]
    ]


class _FakeLLM:
    def __init__(self) -> None:
        self.payloads: list[dict[str, Any]] = []
        self.fail_once = False

    async def completion_async(
        self, *, messages: Any, response_format: Any, **kwargs: Any
    ) -> Any:
        assert kwargs == {"temperature": 0.0, "seed": 42}
        payload = json.loads(messages[1]["content"])
        self.payloads.append(payload)
        if "batch_id" in payload:
            response = {
                "batch_id": payload["batch_id"],
                "ranking": [
                    item["id"]
                    for item in sorted(
                        payload["items"],
                        key=lambda item: int(item["payload"]["answer"]),
                        reverse=True,
                    )
                ],
                "rationale": "Ordered fixture answers.",
            }
        else:
            target = payload["target"]
            body = target.get("payload", target)
            if self.fail_once and body["answer"] == "4":
                self.fail_once = False
                msg = "Injected provider failure"
                raise RuntimeError(msg)
            level = int(body["answer"])
            response = {
                "status": "ok",
                "level": level,
                "confidence": "high",
                "closest_level": level,
                "second_closest_level": level - 1,
                "midpoint_relation": "better" if level > 3 else "worse",
                "is_borderline": False,
                "evidence": ["Fixture answer."],
                "rationale": "Fixture classification.",
            }
            if "target_id" in response_format.model_fields:
                response["target_id"] = target["id"]
        return SimpleNamespace(
            formatted_response=response_format.model_validate(response)
        )


async def test_independent_calibration_blinding_and_resume(
    calibration: dict[str, Any], tmp_path: Path
) -> None:
    llm = _FakeLLM()
    config = LLMConfig(auth_type=AuthType.AzureManagedIdentity)
    kwargs = {
        "llm": llm,
        "llm_config": config,
        "calibration": calibration,
        "targets": _targets(),
        "output_dir": tmp_path,
    }
    records = await score_document_ranking(**kwargs)  # type: ignore[arg-type]
    assert [(row["condition"], row["level"]) for row in records] == [
        ("b50", 2),
        ("b200", 4),
    ]
    assert all(row["votes"] == [row["level"]] * 3 for row in records)
    assert any("batch_id" in payload for payload in llm.payloads)
    for payload in llm.payloads:
        text = json.dumps(payload)
        assert "revealing-condition" not in text
        assert "b50" not in text
        assert "b200" not in text
        assert "question_id" not in text
    calls = len(llm.payloads)
    assert await score_document_ranking(**kwargs) == records  # type: ignore[arg-type]
    assert len(llm.payloads) == calls
    config.call_args = {"temperature": 0.5}
    with pytest.raises(ValueError, match="manifest does not match"):
        await score_document_ranking(**kwargs)  # type: ignore[arg-type]
    assert len(llm.payloads) == calls


async def test_failed_run_keeps_completed_passes(
    calibration: dict[str, Any], tmp_path: Path
) -> None:
    llm = _FakeLLM()
    llm.fail_once = True
    config = LLMConfig(auth_type=AuthType.AzureManagedIdentity)
    with pytest.raises(RuntimeError, match="Injected provider failure"):
        await score_document_ranking(
            llm=llm,  # type: ignore[arg-type]
            llm_config=config,
            calibration=calibration,
            targets=_targets(),
            output_dir=tmp_path,
        )
    saved = json.loads(next(tmp_path.glob("*/scores.json")).read_text())
    assert len(saved["records"]) == 3
    calls = len(llm.payloads)
    records = await score_document_ranking(
        llm=llm,  # type: ignore[arg-type]
        llm_config=config,
        calibration=calibration,
        targets=_targets(),
        output_dir=tmp_path,
    )
    assert len(records) == 2
    assert len(llm.payloads) - calls == 3


async def test_rejects_reference_question_leakage(
    calibration: dict[str, Any], tmp_path: Path
) -> None:
    target = _targets()[0].model_copy(update={"question_id": "reference-question-0"})
    with pytest.raises(ValueError, match="overlaps calibration question IDs"):
        await score_document_ranking(
            llm=_FakeLLM(),  # type: ignore[arg-type]
            llm_config=LLMConfig(auth_type=AuthType.AzureManagedIdentity),
            calibration=calibration,
            targets=[target],
            output_dir=tmp_path,
        )
    assert not list(tmp_path.iterdir())


async def test_frozen_factorial_parity_request_identity_and_independent_repeats(
    calibration: dict[str, Any], tmp_path: Path
) -> None:
    config = LLMConfig(auth_type=AuthType.AzureManagedIdentity)
    llm = _FakeLLM()
    references = tmp_path / "references"
    await score_document_ranking(
        llm=llm,  # type: ignore[arg-type]
        llm_config=config,
        calibration=calibration,
        targets=_targets(),
        output_dir=references,
    )
    before = {path: path.read_bytes() for path in references.glob("*/*.json")}
    frozen = load_frozen_experiment(calibration, references)
    assert len(frozen.parity) == 230
    assert all(check["status"] == "pass" for check in frozen.parity)
    start = len(llm.payloads)
    kwargs = {
        "llm": llm,
        "llm_config": config,
        "experiment": frozen,
        "targets": _targets(),
        "output_dir": tmp_path / "crossed",
        "question_set": "global",
    }
    records = await score_frozen_factorial(**kwargs)  # type: ignore[arg-type]
    assert len(records) == 8
    assert len(llm.payloads) - start == 24
    with pytest.raises(ValueError, match="same two conditions"):
        await score_frozen_factorial(**{**kwargs, "targets": _targets()[:1]})  # type: ignore[arg-type]
    assert all("batch_id" not in payload for payload in llm.payloads[start:])
    for payload in llm.payloads[start:]:
        target = payload["target"]
        assert target["id"] == "target"
        assert {entry["item"]["id"] for entry in payload["reference_exemplars"]} == {
            f"level-{level}" for level in range(1, 6)
        }
    calls = len(llm.payloads)
    assert await score_frozen_factorial(**kwargs) == records  # type: ignore[arg-type]
    assert len(llm.payloads) == calls
    repeated = await score_frozen_factorial(**kwargs, replicate=1)  # type: ignore[arg-type]
    assert len(llm.payloads) - calls == 24
    assert [record["request_sha256"] for record in repeated] == [
        record["request_sha256"] for record in records
    ]
    assert before == {path: path.read_bytes() for path in references.glob("*/*.json")}
    report = analyze_factorial(pd.DataFrame(records), ("b50", "b200"))
    assert len(report["common_summary"]) == 4
    assert report["common_summary"]["b200_wins"].tolist() == [1, 1, 1, 1]
    assert len(report["contrasts"]) == 6
    assert report["interaction"]["win_rate_interaction"].iloc[0] == 0
    repeats = analyze_repeatability(
        pd.DataFrame([*records, *repeated]), ("b50", "b200")
    )
    assert (repeats["exact_agreement"] == 1).all()
    tampered = pd.DataFrame([*records, *repeated])
    tampered.loc[tampered["replicate"] == 1, "request_sha256"] = "different"
    with pytest.raises(ValueError, match="requests differ"):
        analyze_repeatability(tampered, ("b50", "b200"))
    changed = config.model_copy(update={"call_args": {"temperature": 0.1}})
    with pytest.raises(ValueError, match="configuration or implementation changed"):
        await score_frozen_factorial(**{**kwargs, "llm_config": changed})  # type: ignore[arg-type]


async def test_parity_rejects_modified_external_ratings(
    calibration: dict[str, Any], tmp_path: Path
) -> None:
    await score_document_ranking(
        llm=_FakeLLM(),  # type: ignore[arg-type]
        llm_config=LLMConfig(auth_type=AuthType.AzureManagedIdentity),
        calibration=calibration,
        targets=_targets(),
        output_dir=tmp_path,
    )
    path = next(tmp_path.glob("*/reference_state.json"))
    state = json.loads(path.read_text())
    state["ratings"][next(iter(state["ratings"]))] += 1
    path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="Elo replay"):
        load_frozen_experiment(calibration, tmp_path)


async def test_factorial_resumes_without_repeating_successful_peers(
    calibration: dict[str, Any], tmp_path: Path
) -> None:
    llm = _FakeLLM()
    config = LLMConfig(auth_type=AuthType.AzureManagedIdentity)
    references = tmp_path / "references"
    await score_document_ranking(
        llm=llm,  # type: ignore[arg-type]
        llm_config=config,
        calibration=calibration,
        targets=_targets(),
        output_dir=references,
    )
    frozen = load_frozen_experiment(calibration, references)
    kwargs = {
        "llm": llm,
        "llm_config": config,
        "experiment": frozen,
        "targets": _targets(),
        "output_dir": tmp_path / "crossed",
        "question_set": "global",
    }
    llm.fail_once = True
    with pytest.raises(RuntimeError, match="Injected provider failure"):
        await score_frozen_factorial(**kwargs)  # type: ignore[arg-type]
    saved = json.loads(
        next((tmp_path / "crossed").glob("A/*/replicate-0.json")).read_text()
    )
    assert len(saved["records"]) == 3
    calls = len(llm.payloads)
    result = await score_frozen_factorial(**kwargs)  # type: ignore[arg-type]
    assert len(result) == 8
    assert len(llm.payloads) - calls == 21


def test_factorial_complete_cohorts_contrasts_and_global_local() -> None:
    patterns = {
        "A": [1, 0, -1, 1],
        "B": [1, 1, -1, 1],
        "C": [1, 0, -1, 1],
        "D": [1, 1, 1, 1],
    }
    rows = [
        {
            "arm": arm,
            "question_set": "global",
            "question_id": f"q{index}",
            "criteria": criterion,
            "condition": condition,
            "replicate": 0,
            "status": "ok",
            "level": 2 if condition == "a" else 2 + sign,
        }
        for arm, signs in patterns.items()
        for index, sign in enumerate(signs)
        for criterion in ("quality", "relevance")
        for condition in ("a", "b")
    ]
    frame = pd.DataFrame(rows)
    result = analyze_factorial(frame, ("a", "b"))
    contrast = result["contrasts"].set_index(["left", "right"]).loc[("A", "B")]
    assert contrast["b200_win_rate_difference"] == 0.25
    assert result["interaction"]["win_rate_interaction"].iloc[0] == 0.25
    assert result["common_summary"]["questions"].tolist() == [4] * 4
    frame.loc[
        (frame["arm"] == "D")
        & (frame["question_id"] == "q0")
        & (frame["criteria"] == "quality"),
        "level",
    ] = float("nan")
    missing = analyze_factorial(frame, ("a", "b"))
    assert missing["common_summary"]["questions"].tolist() == [3] * 4
    assert missing["summary"].set_index("arm").loc["D", "excluded_missing"] == 1
    frame.loc[frame["level"].isna(), "status"] = "insufficient_evidence"
    missing_status = analyze_factorial(frame, ("a", "b"))["level_agreement"]
    assert (
        missing_status.set_index(["left", "right"]).loc[
            ("A", "D"), "right_insufficient_evidence"
        ]
        == 2
    )
    local = result["directions"].copy()
    local["question_id"] = "local-" + local["question_id"]
    local[list(patterns)] = 0
    comparison = compare_question_sets(result["directions"], local)
    assert comparison.set_index("arm").loc["D", "global_minus_local_win_rate"] == 1
    with pytest.raises(ValueError, match="independent question IDs"):
        compare_question_sets(result["directions"], result["directions"])
    with pytest.raises(ValueError, match="duplicate entries"):
        analyze_factorial(pd.concat([frame, frame.iloc[:1]]), ("a", "b"))


def test_repeatability_selection_is_stratified_and_order_independent() -> None:
    baseline = pd.DataFrame({
        "question_id": ["q1", "q2", "q3", "q4"],
        "absolute_preference": [1, 0, -1, float("nan")],
        "document_ranking_preference": [1, 1, 1, 0],
    })
    chosen = select_repeatability_questions(baseline, per_stratum=1)
    assert set(chosen["stratum"]) == {"agreement", "tie_difference", "reversal"}
    assert "q4" not in set(chosen["question_id"])
    pd.testing.assert_frame_equal(
        chosen, select_repeatability_questions(baseline.iloc[::-1], per_stratum=1)
    )


def test_resolution_mapping_and_ten_level_contract() -> None:
    ratings = {str(index): float(index // 2) for index in range(100)}
    assert map_resolution_levels(ratings, 5) == qed.map_ratings_to_levels(ratings)
    ten = map_resolution_levels(ratings, 10)
    assert set(ten.values()) == set(range(1, 11))
    assert all(ten[str(index)] == ten[str(index + 1)] for index in range(0, 100, 2))
    with pytest.raises(ValueError, match="populate all 10"):
        map_resolution_levels(dict.fromkeys(ratings, 1500.0), 10)
    payload = {
        "status": "ok",
        "level": 10,
        "closest_level": 10,
        "second_closest_level": 9,
        "confidence": "high",
        "midpoint_relation": "better",
        "is_borderline": False,
        "evidence": ["Strong answer."],
        "rationale": "Closest to level ten.",
    }
    assert TenLevelScoreResponse.model_validate(payload).level == 10
    for update in (
        {"level": 11, "closest_level": 11, "second_closest_level": 10},
        {"level": 0},
        {"second_closest_level": 8},
        {"is_borderline": True},
        {"status": "insufficient_evidence"},
    ):
        with pytest.raises(ValidationError):
            TenLevelScoreResponse.model_validate({**payload, **update})
    insufficient = {
        **payload,
        "status": "insufficient_evidence",
        "level": None,
        "closest_level": None,
        "second_closest_level": None,
        "confidence": "n/a",
        "midpoint_relation": "insufficient_evidence",
    }
    assert TenLevelScoreResponse.model_validate(insufficient).level is None


class _ResolutionLLM(_FakeLLM):
    invalid_ten_once = False

    async def completion_async(
        self, *, messages: Any, response_format: Any, **kwargs: Any
    ) -> Any:
        result = await super().completion_async(
            messages=messages, response_format=response_format, **kwargs
        )
        payload = json.loads(messages[1]["content"])
        if len(payload["reference_exemplars"]) == 10:
            response = result.formatted_response
            level = 10 if response.level == 4 else 5
            if self.invalid_ten_once:
                self.invalid_ten_once = False
                level = 11
            result.formatted_response = response.model_copy(
                update={
                    "level": level,
                    "closest_level": level,
                    "second_closest_level": level - 1,
                }
            )
            assert "Level 5 first" in messages[0]["content"]
            assert "1-10" in messages[0]["content"]
        return result


async def test_resolution_frozen_rulers_resume_and_repeats(
    calibration: dict[str, Any], tmp_path: Path
) -> None:
    config = LLMConfig(auth_type=AuthType.AzureManagedIdentity)
    original = json.dumps(calibration, sort_keys=True)
    experiment = build_resolution_experiment(calibration, config)
    assert json.dumps(calibration, sort_keys=True) == original
    scale = experiment.artifact["scales"]["quality"]
    assert (
        scale["5"]["exemplar_sets"] == calibration["scales"]["quality"]["exemplar_sets"]
    )
    assert all(len(members) == 10 for members in scale["10"]["exemplar_sets"].values())
    await save_resolution_experiment(experiment, tmp_path)
    llm = _ResolutionLLM()
    kwargs = {
        "llm": llm,
        "llm_config": config,
        "experiment": experiment,
        "targets": _targets(),
        "output_dir": tmp_path / "global/checkpoints",
        "question_set": "global",
    }
    result = await score_resolution(**kwargs)  # type: ignore[arg-type]
    assert len(llm.payloads) == 12
    assert [(row["level_count"], row["level"]) for row in result] == [
        (5, 2),
        (5, 4),
        (10, 5),
        (10, 10),
    ]
    assert await score_resolution(**kwargs) == result  # type: ignore[arg-type]
    assert len(llm.payloads) == 12
    repeated = await score_resolution(**kwargs, replicate=1)  # type: ignore[arg-type]
    assert len(llm.payloads) == 24
    assert [row["request_sha256"] for row in result] == [
        row["request_sha256"] for row in repeated
    ]
    report = analyze_resolution_repeats(
        pd.DataFrame([*result, *repeated]), ("b50", "b200")
    )
    assert report.loc[
        report.unit == "answer_criterion", "exact_level_agreement"
    ].tolist() == [1, 1]
    assert report.loc[
        report.unit == "question_direction", "exact_direction_agreement"
    ].tolist() == [1, 1, 1, 1]
    repeated[0]["request_sha256"] = "changed"
    with pytest.raises(ValueError, match="Repeat requests differ"):
        analyze_resolution_repeats(pd.DataFrame([*result, *repeated]), ("b50", "b200"))
    for payload in llm.payloads:
        assert "revealing-condition" not in json.dumps(payload)
        assert "b50" not in json.dumps(payload)
    calls = len(llm.payloads)
    ten_only = await score_resolution(**{  # type: ignore[arg-type]
        **kwargs,
        "output_dir": tmp_path / "ten-only",
        "level_counts": (10,),
    })
    assert len(llm.payloads) - calls == 6
    assert len(ten_only) == 2
    assert {row["level_count"] for row in ten_only} == {10}
    assert not (tmp_path / "ten-only/levels-5").exists()
    config.call_args = {"temperature": 0.3}
    with pytest.raises(ValueError, match="model configuration changed"):
        await score_resolution(**kwargs)  # type: ignore[arg-type]


async def test_resolution_failure_preserves_successful_passes(
    calibration: dict[str, Any], tmp_path: Path
) -> None:
    config = LLMConfig(auth_type=AuthType.AzureManagedIdentity)
    llm = _ResolutionLLM()
    llm.fail_once = True
    experiment = build_resolution_experiment(calibration, config)
    kwargs = {
        "llm": llm,
        "llm_config": config,
        "experiment": experiment,
        "targets": _targets(),
        "output_dir": tmp_path,
        "question_set": "global",
    }
    with pytest.raises(RuntimeError, match="Injected provider failure"):
        await score_resolution(**kwargs)  # type: ignore[arg-type]
    saved = json.loads(next(tmp_path.glob("levels-5/*/replicate-0.json")).read_text())
    assert len(saved["records"]) == 3
    calls = len(llm.payloads)
    result = await score_resolution(**kwargs)  # type: ignore[arg-type]
    assert len(llm.payloads) - calls == 9
    assert len(result) == 4
    assert all(row["scoring_seconds"] >= 0 for row in result)


async def test_resolution_retries_invalid_ten_level_response(
    calibration: dict[str, Any], tmp_path: Path
) -> None:
    config = LLMConfig(auth_type=AuthType.AzureManagedIdentity)
    llm = _ResolutionLLM()
    llm.invalid_ten_once = True
    result = await score_resolution(
        llm=llm,  # type: ignore[arg-type]
        llm_config=config,
        experiment=build_resolution_experiment(calibration, config),
        targets=_targets(),
        output_dir=tmp_path,
        question_set="global",
    )
    assert len(llm.payloads) == 13
    assert [(row["level_count"], row["level"]) for row in result] == [
        (5, 2),
        (5, 4),
        (10, 5),
        (10, 10),
    ]


def test_resolution_matched_criterion_and_complete_overall_analysis() -> None:
    rows = [
        {
            "level_count": count,
            "replicate": 0,
            "question_set": "global",
            "question_id": f"q{index}",
            "criteria": criterion,
            "condition": condition,
            "level": (2 if condition == "a" else 2 + sign),
        }
        for count, signs in [(5, [0, 0, -1]), (10, [1, 0, -1])]
        for index, sign in enumerate(signs)
        for criterion in ("quality", "relevance")
        for condition in ("a", "b")
    ]
    frame = pd.DataFrame(rows)
    report = analyze_resolution(frame, ("a", "b"))
    assert len(report["summary"]) == 6
    relevance = report["contrasts"].set_index("criteria").loc["relevance"]
    assert relevance["b200_win_rate_difference_10_minus_5"] == pytest.approx(1 / 3)
    assert relevance["tie_rate_difference_10_minus_5"] == pytest.approx(-1 / 3)
    frame.loc[
        (frame.level_count == 10)
        & (frame.question_id == "q0")
        & (frame.criteria == "quality"),
        "level",
    ] = float("nan")
    missing = analyze_resolution(frame, ("a", "b"))["summary"]
    assert missing.loc[missing.criteria == "overall", "questions"].tolist() == [2, 2]
    assert missing.loc[missing.criteria == "relevance", "questions"].tolist() == [3, 3]
    with pytest.raises(ValueError, match="duplicate entries"):
        analyze_resolution(pd.concat([frame, frame.iloc[:1]]), ("a", "b"))
