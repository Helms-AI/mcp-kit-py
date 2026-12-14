"""Audit logging protocol and built-in writers (memory and JSONL)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, TextIO, runtime_checkable

from .types import JsonObject, OperationKind, TransportKind


@dataclass(frozen=True)
class AuditRecord:
    """Structured audit record emitted for every MCP or CLI command invocation."""

    timestamp: str
    request_id: str
    command_id: str
    transport: TransportKind
    operation: OperationKind
    read_only: bool
    success: bool
    duration_ms: float
    error_code: str | None = None
    error_message: str | None = None
    actor: str | None = None

    @classmethod
    def create(
        cls,
        *,
        request_id: str,
        command_id: str,
        transport: TransportKind,
        operation: OperationKind,
        read_only: bool,
        success: bool,
        duration_ms: float,
        error_code: str | None = None,
        error_message: str | None = None,
        actor: str | None = None,
    ) -> AuditRecord:
        now = datetime.now(timezone.utc).isoformat()
        return cls(
            timestamp=now,
            request_id=request_id,
            command_id=command_id,
            transport=transport,
            operation=operation,
            read_only=read_only,
            success=success,
            duration_ms=round(duration_ms, 3),
            error_code=error_code,
            error_message=error_message,
            actor=actor,
        )

    def to_json(self) -> JsonObject:
        payload: JsonObject = {
            "timestamp": self.timestamp,
            "requestId": self.request_id,
            "commandId": self.command_id,
            "transport": self.transport,
            "operation": self.operation,
            "readOnly": self.read_only,
            "success": self.success,
            "durationMs": self.duration_ms,
        }
        if self.error_code is not None:
            payload["errorCode"] = self.error_code
        if self.error_message is not None:
            payload["errorMessage"] = self.error_message
        if self.actor is not None:
            payload["actor"] = self.actor
        return payload


@runtime_checkable
class AuditWriter(Protocol):
    """Protocol for persisting structured command audit records."""

    def write(self, record: AuditRecord) -> None:
        """Persist a single audit record."""
        ...


class MemoryAuditWriter:
    """In-memory AuditWriter ideal for unit tests and local diagnostics."""

    def __init__(self) -> None:
        self._records: list[AuditRecord] = []

    @property
    def records(self) -> tuple[AuditRecord, ...]:
        return tuple(self._records)

    def write(self, record: AuditRecord) -> None:
        self._records.append(record)

    def clear(self) -> None:
        self._records.clear()


class JsonlAuditWriter:
    """Append-only JSON Lines AuditWriter targeting either a file path or text stream."""

    def __init__(self, target: Path | str | TextIO) -> None:
        if isinstance(target, (str, Path)):
            self._path: Path | None = Path(target)
            self._stream: TextIO | None = None
        else:
            self._path = None
            self._stream = target

    def write(self, record: AuditRecord) -> None:
        line = json.dumps(record.to_json(), sort_keys=True, separators=(",", ":")) + "\n"
        if self._stream is not None:
            self._stream.write(line)
            self._stream.flush()
            return
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(line)
