# Copyright (c) 2025 Microsoft Corporation.
"""Hash-bound checkpoints for calibrated evaluation runs."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from graphrag_storage.file_storage import FileStorage

if TYPE_CHECKING:
    from graphrag_storage import Storage


def content_fingerprint(value: Any) -> str:
    """Hash exact JSON content, without the cache's credential redaction."""
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()


def seal_artifact(artifact: dict[str, Any]) -> dict[str, Any]:
    """Bind a completed artifact to its exact contents."""
    return {**artifact, "artifact_sha256": content_fingerprint(artifact)}


def validate_artifact(artifact: dict[str, Any]) -> None:
    """Reject modified or legacy calibration artifacts."""
    contents = {
        key: value for key, value in artifact.items() if key != "artifact_sha256"
    }
    if (
        artifact.get("schema_version") != 2
        or artifact.get("complete") is not True
        or artifact.get("artifact_sha256") != content_fingerprint(contents)
    ):
        msg = (
            "Calibration is incomplete, modified, or uses an older schema; "
            "regenerate it with absolute-calibrate."
        )
        raise ValueError(msg)


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


async def write_state(storage: Storage, key: str, state: dict[str, Any]) -> None:
    """Write local checkpoints atomically or replace one storage object."""
    content = json.dumps(state, sort_keys=True, allow_nan=False)
    if type(storage) is FileStorage:
        await asyncio.to_thread(_atomic_write, storage.get_path(key), content)
    else:
        await storage.set(key, content)


class CalibratedRunState:
    """Persist validated judgments before canonical replay and seal completion."""

    def __init__(
        self, storage: Storage | None, key: str, manifest: dict[str, Any]
    ) -> None:
        self.storage = storage
        self.key = key
        self.manifest = manifest
        self.manifest_sha256 = content_fingerprint(manifest)
        self._lock = asyncio.Lock()
        self._used_keys: set[str] = set()
        self._state: dict[str, Any] = {
            "schema_version": 1,
            "manifest": manifest,
            "manifest_sha256": self.manifest_sha256,
            "records": {},
            "complete": False,
        }

    async def open(self, *, resume: bool) -> None:
        """Create a fresh checkpoint or validate the exact run being resumed."""
        if resume and self.storage is None:
            msg = "resume requires state_storage"
            raise ValueError(msg)
        existing = await self.storage.get(self.key) if self.storage else None
        if existing is None:
            if resume:
                msg = f"Cannot resume missing run checkpoint: {self.key}"
                raise FileNotFoundError(msg)
            await self._save()
            return
        if not resume:
            msg = (
                f"Run checkpoint already exists: {self.key}; use resume=True "
                "for the same run or choose a new state_key or state_storage."
            )
            raise FileExistsError(msg)
        stored = json.loads(existing)
        contents = {
            key: value for key, value in stored.items() if key != "state_sha256"
        }
        if (
            stored.get("schema_version") != 1
            or stored.get("state_sha256") != content_fingerprint(contents)
            or stored.get("manifest") != self.manifest
            or stored.get("manifest_sha256") != self.manifest_sha256
            or not isinstance(stored.get("records"), dict)
            or type(stored.get("complete")) is not bool
        ):
            msg = "Run checkpoint is modified or its manifest does not match this run."
            raise ValueError(msg)
        self._state = contents

    def get(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Return a persisted response only for an identical request."""
        key = content_fingerprint(request)
        self._used_keys.add(key)
        record = self._state["records"].get(key)
        if record is None:
            return None
        if record.get("request") != request or not isinstance(
            record.get("result"), dict
        ):
            msg = "Persisted judgment does not match its request."
            raise ValueError(msg)
        return copy.deepcopy(record["result"])

    async def record(self, request: dict[str, Any], result: dict[str, Any]) -> None:
        """Durably record a successful judgment without replacing prior results."""
        key = content_fingerprint(request)
        async with self._lock:
            if self._state["complete"]:
                msg = "Completed runs are sealed and cannot accept new judgments."
                raise ValueError(msg)
            existing = self._state["records"].get(key)
            record = {"request": request, "result": result}
            if existing is not None and existing != record:
                msg = "Cannot replace a persisted judgment with a different result."
                raise ValueError(msg)
            self._state["records"][key] = copy.deepcopy(record)
            await self._save()

    async def finish(self, result: Any) -> None:
        """Seal only a complete canonical replay of the persisted judgments."""
        if set(self._state["records"]) != self._used_keys:
            msg = "Run checkpoint contains missing or unexpected judgments."
            raise ValueError(msg)
        if self._state["complete"]:
            if self._state.get("result") != result:
                msg = "Completed run does not match canonical replay."
                raise ValueError(msg)
            return
        self._state["result"] = result
        self._state["complete"] = True
        await self._save()

    async def _save(self) -> None:
        if self.storage is not None:
            await write_state(
                self.storage,
                self.key,
                {**self._state, "state_sha256": content_fingerprint(self._state)},
            )
