# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Reproducibility and parity contracts for calibrated runs."""

import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
import yaml
from graphrag_cache import CacheConfig, CacheType
from graphrag_storage import Storage
from graphrag_storage.file_storage import FileStorage
from graphrag_storage.memory_storage import MemoryStorage
from pydantic import ValidationError
from typer.testing import CliRunner

import benchmark_qed.autoe.calibrated.cache as cache
import benchmark_qed.autoe.calibrated.scoring as scoring
import benchmark_qed.autoe.cli as cli
from benchmark_qed.autoe.calibrated.state import (
    CalibratedRunState,
    content_fingerprint,
    seal_artifact,
    write_state,
)
from benchmark_qed.cache import CachePublishResult, create_default_cache_config
from benchmark_qed.config.llm_config import LLMConfig
from benchmark_qed.config.model.score import Criteria


@pytest.fixture
def config() -> LLMConfig:
    return LLMConfig.model_validate({
        "auth_type": "azure_managed_identity",
        "concurrent_requests": 1,
    })


@pytest.fixture
def items() -> list[scoring.AnswerItem]:
    return [
        scoring.AnswerItem(
            id=f"secret-condition:q{index}",
            condition="secret-condition",
            question_id=f"q{index}",
            question=f"Question {index}",
            answer=f"Answer {index}",
        )
        for index in reversed(range(5))
    ]


@pytest.fixture(params=["file", "memory"])
def storage(request: pytest.FixtureRequest, tmp_path: Path) -> Storage:
    return (
        FileStorage(base_dir=str(tmp_path))
        if request.param == "file"
        else MemoryStorage()
    )


def _score() -> scoring.AbsoluteScoreResponse:
    return scoring.AbsoluteScoreResponse(
        status="ok",
        level=3,
        confidence="medium",
        closest_level=3,
        second_closest_level=2,
        midpoint_relation="similar",
        is_borderline=False,
        evidence=["Concrete evidence."],
        rationale="Comparison with the adjacent exemplars.",
    )


async def _rank(*args: object) -> scoring.BatchRankingResponse:
    await asyncio.sleep(0)
    batch = args[2]
    assert isinstance(batch, list)
    return scoring.BatchRankingResponse(
        ranking=[
            scoring.RankingItem(item_id=item.id, rank=index)
            for index, item in enumerate(
                sorted(batch, key=lambda item: item.id), start=1
            )
        ],
        rationale="Fixture ranking.",
    )


async def _calibrate(
    config: LLMConfig, items: list[scoring.AnswerItem], **kwargs: Any
) -> dict[str, Any]:
    return await scoring.calibrate_answers(
        llm=object(),  # type: ignore[arg-type]
        llm_config=config,
        items=items,
        criteria=[Criteria(name="quality", description="Answer quality.")],
        **kwargs,
    )


@pytest.mark.parametrize("operation", ["ranking", "scoring"])
@pytest.mark.parametrize("canonical_exists", [False, True])
async def test_judgments_survive_lost_cache_publication_leases(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    config: LLMConfig,
    items: list[scoring.AnswerItem],
    evaluation_cache_config: CacheConfig,
    operation: str,
    canonical_exists: bool,
) -> None:
    judgment_cache = cache.CalibratedAbsoluteCache(evaluation_cache_config)
    metadata = cache.build_cache_metadata(
        model=config.model,
        llm_provider=str(config.llm_provider),
        init_args=config.init_args,
        call_args=config.call_args,
        custom_providers=[],
    )
    criterion = Criteria(name="quality", description="Answer quality.")
    response = await _rank(None, None, items) if operation == "ranking" else _score()
    canonical = response.model_copy(update={"rationale": "Canonical judgment."})
    calls = 0

    async def compute(
        *args: object,
    ) -> scoring.BatchRankingResponse | scoring.AbsoluteScoreResponse:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0)
        return response

    monkeypatch.setattr(
        scoring,
        "_rank_batch_impl" if operation == "ranking" else "_score_one_pass_impl",
        compute,
    )
    publish = judgment_cache.publish
    publications: list[CachePublishResult] = []

    async def lose_lease(
        cache_key: str,
        value: dict[str, Any],
        metadata: dict[str, Any],
        *,
        owner_id: str,
        logical_key: str,
    ) -> CachePublishResult:
        if not publications:
            judgment_cache.release(cache_key, owner_id)
            if canonical_exists:
                assert await judgment_cache.claim(cache_key, "other-owner")
                accepted = await publish(
                    cache_key,
                    canonical.model_dump(),
                    metadata,
                    owner_id="other-owner",
                    logical_key=logical_key,
                )
                assert accepted.accepted
            else:
                assert judgment_cache._store.try_acquire(
                    cache_key, owner_id, ttl_seconds=1, now=0
                )
        result = await publish(
            cache_key, value, metadata, owner_id=owner_id, logical_key=logical_key
        )
        publications.append(result)
        return result

    monkeypatch.setattr(judgment_cache, "publish", lose_lease)

    async def evaluate() -> (
        scoring.BatchRankingResponse | scoring.AbsoluteScoreResponse
    ):
        if operation == "ranking":
            return await scoring._rank_batch(
                object(),  # type: ignore[arg-type]
                config,
                items,
                criterion,
                judgment_cache,
                metadata,
            )
        return await scoring._score_one_pass(
            object(),  # type: ignore[arg-type]
            config,
            items[0],
            dict(zip(range(1, 6), items, strict=True)),
            criterion,
            judgment_cache,
            metadata,
        )

    expected = (
        canonical
        if canonical_exists and evaluation_cache_config.type != CacheType.Noop
        else response
    )
    assert await evaluate() == expected
    assert not publications[0].accepted
    assert calls == 1
    if publications[0].value is None:
        assert "cache lease" in caplog.text
        assert "not cached" in caplog.text
    for _ in range(2):
        assert await evaluate() == expected
    assert calls == (
        3
        if evaluation_cache_config.type == CacheType.Noop
        else 1
        if canonical_exists
        else 2
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"level": True, "closest_level": True, "second_closest_level": 2},
        {"level": 3.0},
        {"level": "3"},
        {"is_borderline": "false"},
        {"evidence": ["  "]},
        {"evidence": ["valid", ""]},
        {"unexpected": "field"},
        {"rationale": "  "},
    ],
)
def test_score_validation_is_strict(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        scoring.AbsoluteScoreResponse.model_validate({
            **_score().model_dump(),
            **changes,
        })


@pytest.mark.parametrize("rank", [True, 1.0, "1"])
def test_ranking_positions_are_strict_integers(rank: Any) -> None:
    with pytest.raises(ValidationError):
        scoring.RankingItem(item_id="item-001", rank=rank)


def test_prompt_payloads_do_not_reveal_source_identity(
    items: list[scoring.AnswerItem],
) -> None:
    criterion = Criteria(name="quality", description="Answer quality.")
    changed = [
        item.model_copy(
            update={
                "id": f"other-source:{index}",
                "condition": "other-source",
                "question_id": f"private-{index}",
            }
        )
        for index, item in enumerate(items)
    ]
    assert scoring._ranking_messages(items, criterion) == scoring._ranking_messages(
        changed, criterion
    )
    for batch in (items, changed):
        ranking_payload = json.loads(
            scoring._ranking_messages(batch, criterion)[1]["content"]
        )
        assert all(
            set(item) == {"id", "question", "answer"}
            for item in ranking_payload["items"]
        )
    assert scoring._exemplar_messages(
        items[0], dict(zip(range(1, 6), items, strict=True)), criterion
    ) == scoring._exemplar_messages(
        changed[0], dict(zip(range(1, 6), changed, strict=True)), criterion
    )


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ([], [], {"spearman": 1.0, "changed_order_fraction": 0.0}),
        (["a"], ["a"], {"spearman": 1.0, "changed_order_fraction": 0.0}),
        (
            ["a", "b", "c"],
            ["c", "b", "a"],
            {"spearman": -1.0, "changed_order_fraction": 1.0},
        ),
        (
            ["a", "b", "c"],
            ["a", "c", "b"],
            {"spearman": 0.5, "changed_order_fraction": 1 / 3},
        ),
    ],
)
def test_stability_metrics(
    before: list[str], after: list[str], expected: dict[str, float]
) -> None:
    assert scoring.ranking_stability(before, after) == expected


@pytest.mark.parametrize(
    ("before", "after"),
    [(["a"], ["b"]), (["a", "a"], ["a", "a"]), (["a", "b"], ["a"])],
)
def test_stability_rejects_invalid_populations(
    before: list[str], after: list[str]
) -> None:
    with pytest.raises(ValueError, match="same unique"):
        scoring.ranking_stability(before, after)


@pytest.mark.parametrize("refinement_batches", [0, 8])
async def test_calibration_reports_progress_for_fresh_cached_and_checkpointed_batches(
    monkeypatch: pytest.MonkeyPatch,
    config: LLMConfig,
    items: list[scoring.AnswerItem],
    storage: Storage,
    tmp_path: Path,
    refinement_batches: int,
) -> None:
    calls = 0
    events: list[tuple[str, str, int, int]] = []

    async def rank(*args: object) -> scoring.BatchRankingResponse:
        nonlocal calls
        calls += 1
        return await _rank(*args)

    def report(criterion: str, phase: str, completed: int, total: int) -> None:
        events.append((criterion, phase, completed, total))

    monkeypatch.setattr(scoring, "_rank_batch_impl", rank)
    cache_config = create_default_cache_config(
        tmp_path / "cache", database_name="calibration.sqlite3"
    )
    expected = [
        (criterion, phase, completed, total)
        for criterion in ("quality", "completeness")
        for phase, total in (("initial", 3), ("refinement", min(refinement_batches, 4)))
        for completed in range(total + 1)
    ]
    for checkpoint, resume in ((storage, False), (None, False), (storage, True)):
        events.clear()
        await scoring.calibrate_answers(
            llm=object(),  # type: ignore[arg-type]
            llm_config=config.model_copy(update={"concurrent_requests": 3}),
            items=items,
            criteria=[
                Criteria(name="quality", description="Answer quality."),
                Criteria(name="completeness", description="Answer completeness."),
            ],
            refinement_batches=refinement_batches,
            cache_config=cache_config,
            state_storage=checkpoint,
            resume=resume,
            progress_callback=report,
        )
        assert events == expected
        assert calls == 2 * (3 + min(refinement_batches, 4))


async def test_calibration_resume_replays_and_seals_without_cache(
    monkeypatch: pytest.MonkeyPatch,
    config: LLMConfig,
    items: list[scoring.AnswerItem],
    storage: Storage,
) -> None:
    calls = 0
    events: list[tuple[str, str, int, int]] = []

    def report(criterion: str, phase: str, completed: int, total: int) -> None:
        events.append((criterion, phase, completed, total))

    async def rank(*args: object) -> scoring.BatchRankingResponse:
        nonlocal calls
        calls += 1
        if calls == 3:
            msg = "interrupted provider"
            raise ConnectionError(msg)
        return await _rank(*args)

    monkeypatch.setattr(scoring, "_rank_batch_impl", rank)
    with pytest.raises(ConnectionError, match="interrupted provider"):
        await _calibrate(config, items, state_storage=storage, progress_callback=report)
    assert events == [("quality", "initial", completed, 3) for completed in range(3)]
    checkpoint = json.loads(await storage.get("calibration_run.json"))
    assert not checkpoint["complete"]
    assert len(checkpoint["records"]) == 2
    result = await _calibrate(config, items, state_storage=storage, resume=True)
    assert calls == 8  # Seven successful scheduled judgments and one failed call.
    assert result["complete"]
    assert result["schema_version"] == 2
    scale = result["scales"]["quality"]
    assert set(scale["initial_baseline"]["ratings"]) == {item.id for item in items}
    assert scale["stability"] == scoring.ranking_stability(
        scale["initial_baseline"]["order"], scoring._rating_order(scale["ratings"])
    )
    persisted = json.loads(await storage.get("calibration_run.json"))
    assert persisted["complete"]
    assert persisted["result"] == result
    assert await _calibrate(config, items, state_storage=storage, resume=True) == result
    assert calls == 8
    with pytest.raises(FileExistsError, match="already exists"):
        await _calibrate(config, items, state_storage=storage)


@pytest.mark.parametrize("change", ["items", "seed", "judge", "prompts"])
async def test_resume_rejects_changed_run_before_any_judgment(
    monkeypatch: pytest.MonkeyPatch,
    config: LLMConfig,
    items: list[scoring.AnswerItem],
    storage: Storage,
    change: str,
) -> None:
    monkeypatch.setattr(scoring, "_rank_batch_impl", _rank)
    await _calibrate(config, items, state_storage=storage)
    kwargs: dict[str, Any] = {}
    if change == "items":
        items = [items[0].model_copy(update={"answer": "Changed"}), *items[1:]]
    elif change == "seed":
        kwargs["seed"] = 42
    elif change == "judge":
        config = config.model_copy(update={"model": "another-model"})
    else:
        original = scoring.build_cache_metadata

        def metadata(**kwargs: Any) -> dict[str, Any]:
            return {**original(**kwargs), "prompts_sha256": "changed"}

        monkeypatch.setattr(scoring, "build_cache_metadata", metadata)
    with pytest.raises(ValueError, match="manifest does not match"):
        await _calibrate(config, items, state_storage=storage, resume=True, **kwargs)


async def test_scoring_passes_are_distinct_and_resume_without_cache(
    monkeypatch: pytest.MonkeyPatch,
    config: LLMConfig,
    items: list[scoring.AnswerItem],
    storage: Storage,
) -> None:
    monkeypatch.setattr(scoring, "_rank_batch_impl", _rank)
    calibration = await _calibrate(config, items)
    target = items[0].model_copy(update={"id": "target", "condition": "target"})
    calls = 0

    async def score(*args: object) -> scoring.AbsoluteScoreResponse:
        nonlocal calls
        await asyncio.sleep(0)
        calls += 1
        if calls == 2:
            msg = "interrupted scoring"
            raise ConnectionError(msg)
        return _score()

    monkeypatch.setattr(scoring, "_score_one_pass_impl", score)
    kwargs = {
        "llm": object(),
        "llm_config": config,
        "targets": [target],
        "calibration": calibration,
        "state_storage": storage,
    }
    with pytest.raises(ConnectionError, match="interrupted scoring"):
        await scoring.score_answers(**kwargs)  # type: ignore[arg-type]
    result = await scoring.score_answers(**kwargs, resume=True)  # type: ignore[arg-type]
    assert calls == 4  # Three separate successful passes, despite identical exemplars.
    assert len(result[0]["pass_results"]) == 3
    assert await scoring.score_answers(**kwargs, resume=True) == result  # type: ignore[arg-type]
    assert calls == 4
    checkpoint = json.loads(await storage.get("scoring_run.json"))
    assert checkpoint["manifest"]["reference_sha256"] == calibration["artifact_sha256"]
    assert checkpoint["complete"]
    kwargs["targets"] = [target.model_copy(update={"answer": "Changed"})]
    with pytest.raises(ValueError, match="manifest does not match"):
        await scoring.score_answers(**kwargs, resume=True)  # type: ignore[arg-type]


@pytest.mark.parametrize("change", ["legacy", "judge", "contents", "replay"])
async def test_scoring_rejects_unverifiable_calibration(
    monkeypatch: pytest.MonkeyPatch,
    config: LLMConfig,
    items: list[scoring.AnswerItem],
    change: str,
) -> None:
    monkeypatch.setattr(scoring, "_rank_batch_impl", _rank)
    calibration = await _calibrate(config, items)
    if change == "legacy":
        calibration.pop("artifact_sha256")
    elif change == "judge":
        config = config.model_copy(update={"model": "another-model"})
    else:
        calibration["scales"]["quality"]["ratings"][items[0].id] += 1
        if change == "replay":
            calibration.pop("artifact_sha256")
            calibration = seal_artifact(calibration)
    with pytest.raises(ValueError, match=r"regenerate|same judge|canonical replay"):
        await scoring.score_answers(
            llm=object(),  # type: ignore[arg-type]
            llm_config=config,
            targets=[],
            calibration=calibration,
        )


async def test_checkpoint_rejects_corruption_and_unexpected_records(
    storage: Storage,
) -> None:
    manifest = {"mode": "test"}
    run = CalibratedRunState(storage, "run.json", manifest)
    await run.open(resume=False)
    request = {"job": 1}
    assert run.get(request) is None
    await run.record(request, {"status": "ok"})
    await run.finish({"complete": True})
    with pytest.raises(ValueError, match="sealed"):
        await run.record({"job": 2}, {"status": "ok"})
    persisted = json.loads(await storage.get("run.json"))
    corrupted = copy.deepcopy(persisted)
    corrupted["records"].clear()
    await storage.set("run.json", json.dumps(corrupted))
    with pytest.raises(ValueError, match="modified"):
        await CalibratedRunState(storage, "run.json", manifest).open(resume=True)
    await storage.set("run.json", json.dumps(persisted))
    resumed = CalibratedRunState(storage, "run.json", manifest)
    await resumed.open(resume=True)
    with pytest.raises(ValueError, match="unexpected"):
        await resumed.finish({"complete": True})
    assert resumed.get(request) == {"status": "ok"}
    with pytest.raises(ValueError, match="canonical replay"):
        await resumed.finish({"modified": True})


async def test_resume_requires_an_existing_checkpoint(storage: Storage) -> None:
    with pytest.raises(FileNotFoundError, match="missing"):
        await CalibratedRunState(storage, "missing.json", {}).open(resume=True)
    with pytest.raises(ValueError, match="requires state_storage"):
        await CalibratedRunState(None, "missing.json", {}).open(resume=True)


async def test_external_cancellation_stops_workers() -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def worker() -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    task = asyncio.create_task(scoring._gather_workers([asyncio.create_task(worker())]))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled.is_set()


async def test_checkpoint_manifest_hash_is_bound_to_exact_contents(
    storage: Storage,
) -> None:
    run = CalibratedRunState(storage, "run.json", {"answer": "original"})
    await run.open(resume=False)
    stored = json.loads(await storage.get("run.json"))
    assert stored["manifest_sha256"] == content_fingerprint(stored["manifest"])


async def test_repeated_initial_batches_get_separate_cached_judgments(
    monkeypatch: pytest.MonkeyPatch,
    config: LLMConfig,
    items: list[scoring.AnswerItem],
    tmp_path: Path,
) -> None:
    calls = 0

    def batches(*args: object, **kwargs: object) -> list[list[str]]:
        return [[item.id for item in items]] * 3

    async def rank(*args: object) -> scoring.BatchRankingResponse:
        nonlocal calls
        calls += 1
        return await _rank(*args)

    monkeypatch.setattr(scoring, "schedule_batches", batches)
    monkeypatch.setattr(scoring, "_rank_batch_impl", rank)
    cache = create_default_cache_config(tmp_path, database_name="cache.sqlite3")
    first = await _calibrate(config, items, cache_config=cache, refinement_batches=0)
    second = await _calibrate(config, items, cache_config=cache, refinement_batches=0)
    assert calls == 3
    assert first == second
    assert first["scales"]["quality"]["stability"] == {
        "spearman": 1.0,
        "changed_order_fraction": 0.0,
    }


async def test_concurrent_scoring_successes_survive_a_failed_pass(
    monkeypatch: pytest.MonkeyPatch,
    config: LLMConfig,
    items: list[scoring.AnswerItem],
    storage: Storage,
) -> None:
    monkeypatch.setattr(scoring, "_rank_batch_impl", _rank)
    calibration = await _calibrate(config, items)
    calls = 0

    async def score(*args: object) -> scoring.AbsoluteScoreResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            msg = "one failed pass"
            raise ConnectionError(msg)
        await asyncio.sleep(0.01)
        return _score()

    monkeypatch.setattr(scoring, "_score_one_pass_impl", score)
    config = config.model_copy(update={"concurrent_requests": 3})
    kwargs = {
        "llm": object(),
        "llm_config": config,
        "targets": [items[0]],
        "calibration": calibration,
        "state_storage": storage,
    }
    with pytest.raises(ConnectionError, match="one failed pass"):
        await scoring.score_answers(**kwargs)  # type: ignore[arg-type]
    checkpoint = json.loads(await storage.get("scoring_run.json"))
    assert len(checkpoint["records"]) == 2
    result = await scoring.score_answers(**kwargs, resume=True)  # type: ignore[arg-type]
    assert calls == 4
    assert result[0]["votes"] == [3, 3, 3]


@pytest.mark.parametrize("cache_type", ["sqlite", "json"])
def test_cli_automatically_reuses_calibration_and_scoring_outputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cache_type: str
) -> None:
    rank_calls = 0
    score_calls = 0
    interrupt_ranking = True
    interrupt_scoring = True

    async def rank(*args: object) -> scoring.BatchRankingResponse:
        nonlocal rank_calls, interrupt_ranking
        if rank_calls == 2 and interrupt_ranking:
            interrupt_ranking = False
            msg = "interrupted calibration"
            raise ConnectionError(msg)
        rank_calls += 1
        return await _rank(*args)

    async def score(*args: object) -> scoring.AbsoluteScoreResponse:
        nonlocal score_calls, interrupt_scoring
        if score_calls == 2 and interrupt_scoring:
            interrupt_scoring = False
            msg = "interrupted scoring"
            raise ConnectionError(msg)
        await asyncio.sleep(0)
        score_calls += 1
        return _score()

    model = SimpleNamespace(metrics_store=SimpleNamespace(get_metrics=dict))
    monkeypatch.setattr(cli.ModelFactory, "create_chat_model", lambda config: model)
    monkeypatch.setattr(scoring, "_rank_batch_impl", rank)
    monkeypatch.setattr(scoring, "_score_one_pass_impl", score)
    inputs = tmp_path / "answers.json"
    inputs.write_text(
        json.dumps([
            {
                "question_id": f"q{index}",
                "question_text": "Question",
                "answer": "Answer",
            }
            for index in reversed(range(5))
        ]),
        encoding="utf-8",
    )
    calibration_settings = tmp_path / "calibration.yaml"
    calibration_settings.write_text(
        yaml.safe_dump({
            "calibration": [{"name": "reference", "answer_base_path": str(inputs)}],
            "criteria": [{"name": "quality", "description": "Answer quality."}],
            "llm_config": {
                "auth_type": "azure_managed_identity",
                "concurrent_requests": 1,
            },
            "cache_config": {
                "type": cache_type,
                "storage": {"type": "file", "base_dir": str(tmp_path / "cache")},
                "database_name": "calibration.sqlite3",
            },
        }),
        encoding="utf-8",
    )
    runner = CliRunner()
    output = tmp_path / "calibration"
    output.mkdir()
    (output / "calibration_run.json").write_text("legacy checkpoint")
    arguments = ["absolute-calibrate", str(calibration_settings), str(output)]
    result = runner.invoke(cli.app, arguments)
    assert isinstance(result.exception, ConnectionError)
    assert rank_calls == 2
    assert "Loading calibration answers for reference" in result.output
    assert "Loaded 5 answers for reference" in result.output
    assert "Calibrating 5 answers across 1 criteria" in result.output
    assert "Starting quality initial: 3 ranking batches" in result.output
    assert not (output / "calibration.json").exists()
    result = runner.invoke(cli.app, arguments)
    assert result.exit_code == 0, result.output
    assert rank_calls == 7
    assert "Starting quality refinement: 4 ranking batches" in result.output
    assert "Completed quality initial: 3/3 ranking batches" in result.output
    assert "Completed quality refinement: 4/4 ranking batches" in result.output
    assert "Calibration complete. Writing" in result.output
    assert (output / "calibration_run.json").read_text() == "legacy checkpoint"
    summary = pd.read_csv(output / "calibration_summary.csv")
    assert {"refinement_spearman", "refinement_changed_order_fraction"} <= set(
        summary.columns
    )
    result = runner.invoke(cli.app, arguments)
    assert result.exit_code == 0, result.output
    assert rank_calls == 7
    assert "Skipping generation" in result.output
    (output / "calibration.json").unlink()
    result = runner.invoke(cli.app, arguments)
    assert result.exit_code == 0, result.output
    assert rank_calls == 7
    calibration_config = yaml.safe_load(calibration_settings.read_text())
    calibration_config["seed"] = 42
    calibration_config["cache_config"] = {"type": "none", "storage": None}
    calibration_settings.write_text(yaml.safe_dump(calibration_config))
    result = runner.invoke(cli.app, arguments)
    assert result.exit_code == 0, result.output
    assert rank_calls == 7
    (output / "calibration.json").unlink()
    result = runner.invoke(cli.app, arguments)
    assert result.exit_code == 0, result.output
    assert rank_calls == 14
    result = runner.invoke(cli.app, [*arguments, "--resume"])
    assert result.exit_code == 2, result.output
    assert rank_calls == 14
    assert "No such option" in result.output

    calibration_config["refinement_batches"] = 0
    calibration_settings.write_text(yaml.safe_dump(calibration_config))
    (output / "calibration.json").unlink()
    result = runner.invoke(cli.app, arguments)
    assert result.exit_code == 0, result.output
    assert rank_calls == 17
    assert "Skipping quality refinement: no ranking batches" in result.output
    assert "Starting quality refinement" not in result.output

    settings = tmp_path / "scoring.yaml"
    settings.write_text(
        yaml.safe_dump({
            "calibration_path": str(output / "calibration.json"),
            "generated": [{"name": "holdout", "answer_base_path": str(inputs)}],
            "llm_config": {
                "auth_type": "azure_managed_identity",
                "concurrent_requests": 1,
            },
            "cache_config": {
                "type": cache_type,
                "storage": {"type": "file", "base_dir": str(tmp_path / "cache")},
                "database_name": "scoring.sqlite3",
            },
        }),
        encoding="utf-8",
    )
    score_output = tmp_path / "scores"
    arguments = ["absolute-score", str(settings), str(score_output)]
    result = runner.invoke(cli.app, arguments)
    assert isinstance(result.exception, ConnectionError)
    assert score_calls == 2
    assert not (score_output / "calibrated_absolute_scores-holdout.csv").exists()
    result = runner.invoke(cli.app, arguments)
    assert result.exit_code == 0, result.output
    assert score_calls == 15
    assert (score_output / "calibrated_absolute_scores-holdout.csv").exists()
    assert not list(score_output.glob("scoring_run-*.json"))
    result = runner.invoke(cli.app, arguments)
    assert result.exit_code == 0, result.output
    assert score_calls == 15
    assert "Skipping generation" in result.output
    (score_output / "calibrated_absolute_scores-holdout.csv").unlink()
    result = runner.invoke(cli.app, arguments)
    assert result.exit_code == 0, result.output
    assert score_calls == 15
    scoring_config = yaml.safe_load(settings.read_text())
    scoring_config["passes"] = 1
    scoring_config["cache_config"] = {"type": "none", "storage": None}
    settings.write_text(yaml.safe_dump(scoring_config))
    result = runner.invoke(cli.app, [*arguments, "--resume"])
    assert result.exit_code == 2, result.output
    assert score_calls == 15
    assert "No such option" in result.output
    scoring_config["generated"].append({
        "name": "new-holdout",
        "answer_base_path": str(inputs),
    })
    settings.write_text(yaml.safe_dump(scoring_config))
    result = runner.invoke(cli.app, arguments)
    assert result.exit_code == 0, result.output
    assert score_calls == 20
    assert len(pd.read_csv(score_output / "calibrated_absolute_summary.csv")) == 2
    (score_output / "calibrated_absolute_scores-holdout.csv").unlink()
    result = runner.invoke(cli.app, arguments)
    assert result.exit_code == 0, result.output
    assert score_calls == 25
    assert (score_output / "calibrated_absolute_scores-holdout.csv").exists()


async def test_atomic_checkpoint_failure_keeps_previous_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    storage = FileStorage(base_dir=str(tmp_path))
    await write_state(storage, "run.json", {"original": True})

    def fail_replace(self: Path, target: Path) -> Path:
        msg = "replacement failed"
        raise OSError(msg)

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="replacement failed"):
        await write_state(storage, "run.json", {"modified": True})
    assert json.loads(await storage.get("run.json")) == {"original": True}
    assert [path.name for path in tmp_path.iterdir()] == ["run.json"]


def test_prompt_contents_change_judge_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for path in scoring.CALIBRATED_PROMPTS.glob("*.txt"):
        (tmp_path / path.name).write_text(
            path.read_text(encoding="utf-8"), encoding="utf-8"
        )
    monkeypatch.setattr(
        cache.calibrated_prompts, "__file__", str(tmp_path / "__init__.py")
    )
    kwargs = {
        "model": "test-model",
        "llm_provider": "openai.chat",
        "init_args": {},
        "call_args": {},
        "custom_providers": [],
    }
    original = cache.build_cache_metadata(**kwargs)  # type: ignore[arg-type]
    prompt = tmp_path / "ranking_system_prompt.txt"
    prompt.write_text("Changed judging instructions.", encoding="utf-8")
    changed = cache.build_cache_metadata(**kwargs)  # type: ignore[arg-type]
    assert original["prompts_sha256"] != changed["prompts_sha256"]
    assert scoring._judge_identity(original) != scoring._judge_identity(changed)


async def test_artifacts_do_not_expose_provider_credentials_or_endpoints(
    monkeypatch: pytest.MonkeyPatch,
    config: LLMConfig,
    items: list[scoring.AnswerItem],
    storage: Storage,
) -> None:
    monkeypatch.setattr(scoring, "_rank_batch_impl", _rank)
    config = config.model_copy(
        update={
            "init_args": {
                "api_key": "private-provider-key",
                "azure_endpoint": "https://private-provider.example.test",
            }
        }
    )
    artifact = await _calibrate(config, items, state_storage=storage)
    for content in (
        json.dumps(artifact),
        await storage.get("calibration_run.json"),
    ):
        assert "private-provider-key" not in content
        assert "private-provider.example.test" not in content


async def test_scoring_rejects_duplicate_target_ids(
    monkeypatch: pytest.MonkeyPatch,
    config: LLMConfig,
    items: list[scoring.AnswerItem],
) -> None:
    monkeypatch.setattr(scoring, "_rank_batch_impl", _rank)
    calibration = await _calibrate(config, items)
    with pytest.raises(ValueError, match="target item IDs must be unique"):
        await scoring.score_answers(
            llm=object(),  # type: ignore[arg-type]
            llm_config=config,
            targets=[items[0], items[0]],
            calibration=calibration,
        )
