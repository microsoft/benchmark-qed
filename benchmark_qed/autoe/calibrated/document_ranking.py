# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Optional bridge to the calibrated-document-ranking reference implementation."""

# ruff: file-ignore[private-member-access] - preserve the external implementation's internal scoring logic

from __future__ import annotations

import asyncio
import importlib
import json
import logging
from itertools import starmap
from pathlib import Path
from typing import TYPE_CHECKING, Any

from graphrag_storage.file_storage import FileStorage
from pydantic import BaseModel, ConfigDict

from benchmark_qed.autoe.calibrated.cache import build_cache_metadata
from benchmark_qed.autoe.calibrated.scoring import (
    AbsoluteScoreLLMResponse,
    AnswerItem,
)
from benchmark_qed.autoe.calibrated.state import (
    CalibratedRunState,
    content_fingerprint,
    validate_artifact,
)
from benchmark_qed.llm import chat

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from types import ModuleType

    from graphrag_llm.completion import LLMCompletion

    from benchmark_qed.config.llm_config import LLMConfig

log = logging.getLogger(__name__)


class _RankingResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch_id: str
    ranking: list[str]
    rationale: str


class _ExemplarResponse(AbsoluteScoreLLMResponse):
    target_id: str


class _Judge:
    """Keep the external prompts and validation, using the configured QED transport."""

    def __init__(
        self,
        llm: LLMCompletion,
        config: LLMConfig,
        identity: dict[str, Any],
        provider: ModuleType,
        loop: asyncio.AbstractEventLoop,
        complete_callback: Callable[[str], None] | None,
    ) -> None:
        self.llm = llm
        self.config = config
        self._identity = identity
        self.provider = provider
        self.loop = loop
        self.complete_callback = complete_callback
        self.semaphore = asyncio.Semaphore(config.concurrent_requests)

    def identity(self) -> dict[str, Any]:
        return self._identity

    async def complete(
        self,
        messages: Any,
        response_format: type[_RankingResponse | _ExemplarResponse],
        parse: Callable[[str], Any],
    ) -> Any:
        async with self.semaphore:
            for attempt in range(3):
                response = await chat(
                    self.llm,
                    messages=messages,
                    response_format=response_format,
                    **self.config.call_args,
                )
                formatted = response.formatted_response
                try:
                    result = parse(
                        formatted.model_dump_json() if formatted is not None else "null"
                    )
                except (ValueError, self.provider.ProviderError) as error:
                    if attempt == 2:
                        raise
                    log.warning("Retrying invalid document-ranking response: %s", error)
                    messages = [
                        *messages,
                        {
                            "role": "user",
                            "content": f"Correct the response contract violation: {error}",
                        },
                    ]
                else:
                    return result
        msg = "Document-ranking semantic retries were exhausted."
        raise RuntimeError(msg)

    def rank(self, batch: Any, items: Any, dimension: Any) -> Any:
        def parse(text: str) -> Any:
            result = self.provider._parse_ranking_output(text)
            ranking = importlib.import_module("generic_elo_ranking.ranking")
            ranking.validate_batch_result(batch, result)
            return result

        result = asyncio.run_coroutine_threadsafe(
            self.complete(
                self.provider._messages(batch, items, dimension),
                _RankingResponse,
                parse,
            ),
            self.loop,
        ).result()
        if self.complete_callback is not None:
            self.loop.call_soon_threadsafe(self.complete_callback, dimension.id)
        return result

    async def score(self, target: Any, exemplars: Any, dimension: Any) -> Any:
        result = await self.complete(
            self.provider._exemplar_messages(target, exemplars, dimension),
            _ExemplarResponse,
            lambda text: self.provider._parse_exemplar_score(text, target.id),
        )
        return result.to_dict()


async def score_document_ranking(
    *,
    llm: LLMCompletion,
    llm_config: LLMConfig,
    calibration: dict[str, Any],
    targets: Sequence[AnswerItem],
    output_dir: Path,
    complete_callback: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Independently calibrate and score using the installed external implementation.

    The bridge deliberately reuses its internal prompt/parser and percentile/voting
    helpers: those are not public APIs, so their source is hash-bound to every run.
    Only the model transport and structured-response schema use QED infrastructure,
    preserving managed-identity authentication and the experiment's call arguments.
    """
    validate_artifact(calibration)
    if llm_config.concurrent_requests < 1:
        msg = "Document ranking requires positive concurrent_requests."
        raise ValueError(msg)
    if not targets or len({target.id for target in targets}) != len(targets):
        msg = "Document-ranking targets must be nonempty and uniquely identified."
        raise ValueError(msg)
    references = [
        AnswerItem.model_validate(item)
        for _, item in sorted(calibration["items"].items())
    ]
    if {item.question_id for item in references} & {
        target.question_id for target in targets
    }:
        msg = "Document-ranking evaluation overlaps calibration question IDs."
        raise ValueError(msg)

    try:
        backend = importlib.import_module("generic_elo_ranking")
    except ModuleNotFoundError as error:
        if error.name != "generic_elo_ranking":
            raise
        msg = (
            "Install the local comparison implementation in the notebook environment: "
            "uv pip install -e /path/to/calibrated-document-ranking"
        )
        raise ImportError(msg) from error
    provider = importlib.import_module("generic_elo_ranking.openai_judge")
    voting = importlib.import_module("generic_elo_ranking.wiki_corpus")
    if backend.__file__ is None:
        msg = "Document-ranking package must have inspectable Python sources."
        raise ValueError(msg)
    source = {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(Path(backend.__file__).parent.glob("*.py"))
    }
    metadata = build_cache_metadata(
        model=llm_config.model,
        llm_provider=str(llm_config.llm_provider),
        init_args=llm_config.init_args,
        call_args=llm_config.call_args,
        custom_providers=[
            provider.model_dump() for provider in llm_config.custom_providers
        ],
    )
    identity = {
        "adapter": "qed-document-ranking-bridge",
        "version": 1,
        "model": llm_config.model,
        "llm_provider": str(llm_config.llm_provider),
        "configuration_sha256": content_fingerprint(metadata),
        "implementation_sha256": content_fingerprint(source),
    }
    judge = _Judge(
        llm,
        llm_config,
        identity,
        provider,
        asyncio.get_running_loop(),
        complete_callback,
    )

    def blinded(items: Sequence[AnswerItem], prefix: str) -> list[Any]:
        return [
            backend.Item(
                f"{prefix}-{index:04d}",
                f"Answer {index:04d}",
                {"question": item.question, "answer": item.answer},
            )
            for index, item in enumerate(items, 1)
        ]

    reference_items = blinded(references, "reference")
    target_items = blinded(targets, "target")
    policy = calibration["policy"]
    records: list[dict[str, Any]] = []
    for criterion_name, scale in sorted(calibration["scales"].items()):
        # Criterion names are metadata, not trusted path components.
        criterion_dir = output_dir / content_fingerprint(criterion_name)[:16]
        criterion_dir.mkdir(parents=True, exist_ok=True)
        dimension = backend.Dimension(
            criterion_name,
            scale["criterion"]["name"],
            scale["criterion"]["description"]
            + "\nEvaluate each answer against its own question in the payload.",
        )
        reference_path = criterion_dir / "reference_state.json"

        def calibrate(
            dimension: Any = dimension, reference_path: Path = reference_path
        ) -> Any:
            engine = backend.RankingEngine(
                reference_items,
                dimension,
                judge,
                reference_path,
                config=backend.EloConfig(
                    k_factor=policy["k_factor"],
                    initial_rating=policy["initial_rating"],
                ),
                scheduling=policy,
                resume=reference_path.exists(),
            )
            if not engine.state.get("complete"):
                engine.run_batches(
                    backend.schedule_batches(
                        reference_items,
                        max_batch_size=policy["max_batch_size"],
                        appearances=policy["appearances"],
                        seed=policy["seed"],
                    ),
                    workers=llm_config.concurrent_requests,
                )
                engine.record_phase_baseline("initial", 0)
                engine.run_batches(
                    backend.build_refinement_batches(
                        engine.state["phase_baselines"]["initial"]["ratings"],
                        max_batch_size=policy["max_batch_size"],
                        max_batches=policy["refinement_batches"],
                    ),
                    workers=llm_config.concurrent_requests,
                )
                engine.finish(baseline_phase="initial")
            return engine.state

        state = await asyncio.to_thread(calibrate)
        exemplar_sets = voting._select_percentile_exemplars(state, reference_items)
        manifest = {
            "method": "document-ranking-unseen",
            "judge": identity,
            "dimension": dimension.to_dict(),
            "reference_sha256": content_fingerprint(state),
            "targets": [item.model_dump() for item in targets],
            "percentile_order": [50, 75, 25],
        }
        run = CalibratedRunState(
            FileStorage(base_dir=str(criterion_dir)), "scores.json", manifest
        )
        await run.open(resume=(criterion_dir / "scores.json").exists())

        async def score_target(
            target: AnswerItem,
            blinded_target: Any,
            *,
            run: CalibratedRunState = run,
            exemplar_sets: Any = exemplar_sets,
            dimension: Any = dimension,
            criterion_name: str = criterion_name,
        ) -> dict[str, Any]:
            passes = []
            for pass_index, percentile in enumerate((50, 75, 25), 1):
                request = {
                    "target_id": blinded_target.id,
                    "pass_index": pass_index,
                    "percentile": percentile,
                }
                result = run.get(request)
                if result is None:
                    result = await judge.score(
                        blinded_target, exemplar_sets[percentile], dimension
                    )
                    await run.record(request, result)
                    if complete_callback is not None:
                        complete_callback(criterion_name)
                validated = provider._parse_exemplar_score(
                    json.dumps(result), blinded_target.id
                )
                passes.append({**request, "result": validated.to_dict()})
            consensus = voting._aggregate_unseen_passes(blinded_target.id, passes, 3)
            return {
                **consensus,
                "item_id": target.id,
                "question_id": target.question_id,
                "condition": target.condition,
                "criteria": criterion_name,
            }

        # Persist successful peers even if another target fails, before surfacing errors.
        results = await asyncio.gather(
            *starmap(score_target, zip(targets, target_items, strict=True)),
            return_exceptions=True,
        )
        criterion_records = []
        for result in results:
            if isinstance(result, BaseException):
                raise result
            criterion_records.append(result)
        await run.finish(criterion_records)
        records.extend(criterion_records)
    return records
