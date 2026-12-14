"""Unified CommandSpec and CommandRegistry enforcing MCP / CLI parity."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, is_dataclass, fields as dataclass_fields
from typing import Callable, Generic, Protocol, Sequence, TypeVar, runtime_checkable

from .audit import AuditRecord, AuditWriter
from .types import (
    CommandHandler,
    CommandInputValidator,
    CommandNotFoundError,
    CommandOutputSerializer,
    ExecutionResult,
    JsonObject,
    JsonValue,
    McpKitError,
    OperationKind,
    ParityViolationError,
    ReadOnlyViolationError,
    RegistrationError,
    TCtx,
    TIn,
    TOut,
    ToolAnnotations,
    TransportKind,
    ValidationError,
    coerce_json_object,
    coerce_json_value,
)

WRITE_DESCRIPTION_PREFIX: str = "[WRITE] "

TModel = TypeVar("TModel")
TModel_co = TypeVar("TModel_co", covariant=True)


def _default_serialize_output(output: object) -> JsonValue:
    """Serialize dataclass or JSON-compatible output values without Any."""
    if is_dataclass(output) and not isinstance(output, type):
        mapped: JsonObject = {}
        for item in dataclass_fields(output):
            mapped[item.name] = _default_serialize_output(getattr(output, item.name))
        return mapped
    return coerce_json_value(output)


class NoOpValidator:
    """Validator that accepts any valid JSON object as-is."""

    def validate(self, raw: JsonObject) -> JsonObject:
        return coerce_json_object(raw)


class ObjectValidator(Generic[TIn]):
    """Adapter wrapping a typed parser callable into a CommandInputValidator."""

    def __init__(self, parser: Callable[[JsonObject], TIn]) -> None:
        self._parser = parser

    def validate(self, raw: JsonObject) -> TIn:
        try:
            return self._parser(raw)
        except ValidationError:
            raise
        except (ValueError, TypeError, KeyError) as exc:
            raise ValidationError(str(exc)) from exc


@runtime_checkable
class PydanticModelClass(Protocol[TModel_co]):
    """Structural protocol for Pydantic v2 BaseModel classes without importing pydantic."""

    def model_validate(self, obj: JsonObject) -> TModel_co:
        ...


class PydanticValidator(Generic[TModel]):
    """Zero-import-dependency validator adapter for Pydantic v2 models."""

    def __init__(self, model_cls: PydanticModelClass[TModel]) -> None:
        self._model_cls = model_cls

    def validate(self, raw: JsonObject) -> TModel:
        try:
            return self._model_cls.model_validate(raw)
        except ValidationError:
            raise
        except Exception as exc:
            raise ValidationError(str(exc)) from exc


@dataclass(frozen=True)
class CommandSpec(Generic[TIn, TOut, TCtx]):
    """Canonical specification for a single command exposed via both MCP and CLI."""

    id: str
    mcp_name: str
    cli_path: tuple[str, ...]
    description: str
    operation: OperationKind
    input_schema: JsonObject
    validator: CommandInputValidator[TIn]
    handler: CommandHandler[TIn, TOut, TCtx]
    read_only_description: str | None = None
    serializer: CommandOutputSerializer[TOut] | None = None
    annotations: ToolAnnotations | None = None

    @property
    def is_mutating(self) -> bool:
        return self.operation in ("write", "destructive")

    def effective_description(self, *, read_only: bool = False) -> str:
        if read_only and self.read_only_description is not None:
            return self.read_only_description
        return self.description

    def effective_annotations(self) -> ToolAnnotations:
        if self.annotations is not None:
            return self.annotations
        return ToolAnnotations(
            read_only_hint=not self.is_mutating,
            destructive_hint=self.operation == "destructive",
            idempotent_hint=self.operation == "read",
            open_world_hint=False,
        )


@dataclass(frozen=True)
class RegisteredCommand(Generic[TCtx]):
    """Type-erased, strictly typed runtime binding stored inside CommandRegistry."""

    id: str
    mcp_name: str
    cli_path: tuple[str, ...]
    description: str
    read_only_description: str | None
    operation: OperationKind
    input_schema: JsonObject
    annotations: ToolAnnotations
    invoke: Callable[[JsonObject, TCtx], JsonValue]

    @property
    def is_mutating(self) -> bool:
        return self.operation in ("write", "destructive")

    def effective_description(self, *, read_only: bool = False) -> str:
        if read_only and self.read_only_description is not None:
            return self.read_only_description
        return self.description

    def to_mcp_tool(self, *, read_only: bool = False) -> JsonObject:
        return {
            "name": self.mcp_name,
            "description": self.effective_description(read_only=read_only),
            "inputSchema": self.input_schema,
            "annotations": self.annotations.to_mcp_dict(),
        }


@dataclass(frozen=True)
class ParityReport:
    """Result of CommandRegistry.verify_parity()."""

    ok: bool
    command_count: int
    issues: tuple[str, ...]


class CommandRegistry(Generic[TCtx]):
    """Central registry enforcing naming, safety, uniqueness, and MCP/CLI parity."""

    def __init__(self, tool_prefix: str) -> None:
        cleaned = tool_prefix.strip()
        if not cleaned:
            raise RegistrationError("tool_prefix must be a non-empty string")
        self._tool_prefix: str = cleaned if cleaned.endswith("_") else f"{cleaned}_"
        self._by_id: dict[str, RegisteredCommand[TCtx]] = {}
        self._by_mcp_name: dict[str, RegisteredCommand[TCtx]] = {}
        self._by_cli_path: dict[tuple[str, ...], RegisteredCommand[TCtx]] = {}
        self._ordered: list[RegisteredCommand[TCtx]] = []

    @property
    def tool_prefix(self) -> str:
        return self._tool_prefix

    def register(self, spec: CommandSpec[TIn, TOut, TCtx]) -> RegisteredCommand[TCtx]:
        """Validate invariants and register a CommandSpec."""
        if not spec.id.strip():
            raise RegistrationError("CommandSpec.id must be non-empty")
        if not spec.mcp_name.startswith(self._tool_prefix):
            raise RegistrationError(
                f"Command '{spec.id}' mcp_name '{spec.mcp_name}' must start with "
                f"'{self._tool_prefix}'"
            )
        if not spec.cli_path or any(not seg.strip() for seg in spec.cli_path):
            raise RegistrationError(
                f"Command '{spec.id}' must define a non-empty cli_path with non-empty segments"
            )
        if spec.is_mutating and not spec.description.startswith(WRITE_DESCRIPTION_PREFIX):
            raise RegistrationError(
                f"Mutating command '{spec.id}' ({spec.operation}) description must start with "
                f"'{WRITE_DESCRIPTION_PREFIX}'"
            )
        if not spec.is_mutating and spec.description.startswith(WRITE_DESCRIPTION_PREFIX):
            raise RegistrationError(
                f"Read-only command '{spec.id}' description must not start with "
                f"'{WRITE_DESCRIPTION_PREFIX}'"
            )
        if spec.id in self._by_id:
            raise RegistrationError(f"Duplicate command id: '{spec.id}'")
        if spec.mcp_name in self._by_mcp_name:
            raise RegistrationError(f"Duplicate mcp_name: '{spec.mcp_name}'")
        if spec.cli_path in self._by_cli_path:
            joined = " ".join(spec.cli_path)
            raise RegistrationError(f"Duplicate cli_path: '{joined}'")

        def _invoke(raw: JsonObject, ctx: TCtx) -> JsonValue:
            validated: TIn = spec.validator.validate(raw)
            result: TOut = spec.handler(validated, ctx)
            if spec.serializer is not None:
                return spec.serializer.serialize(result)
            return _default_serialize_output(result)

        bound = RegisteredCommand[TCtx](
            id=spec.id,
            mcp_name=spec.mcp_name,
            cli_path=spec.cli_path,
            description=spec.description,
            read_only_description=spec.read_only_description,
            operation=spec.operation,
            input_schema=spec.input_schema,
            annotations=spec.effective_annotations(),
            invoke=_invoke,
        )

        self._by_id[bound.id] = bound
        self._by_mcp_name[bound.mcp_name] = bound
        self._by_cli_path[bound.cli_path] = bound
        self._ordered.append(bound)
        return bound

    def get_by_id(self, command_id: str) -> RegisteredCommand[TCtx]:
        found = self._by_id.get(command_id)
        if found is None:
            raise CommandNotFoundError(command_id)
        return found

    def get_by_mcp_name(self, mcp_name: str) -> RegisteredCommand[TCtx]:
        found = self._by_mcp_name.get(mcp_name)
        if found is None:
            raise CommandNotFoundError(mcp_name)
        return found

    def get_by_cli_path(self, cli_path: Sequence[str]) -> RegisteredCommand[TCtx]:
        key = tuple(cli_path)
        found = self._by_cli_path.get(key)
        if found is None:
            raise CommandNotFoundError(" ".join(key))
        return found

    def list_commands(self, *, read_only: bool = False) -> tuple[RegisteredCommand[TCtx], ...]:
        if not read_only:
            return tuple(self._ordered)
        return tuple(cmd for cmd in self._ordered if not cmd.is_mutating)

    def verify_parity(self, *, strict: bool = False) -> ParityReport:
        """Verify 1:1 parity and contract invariants across all registered commands."""
        issues: list[str] = []

        if len(self._by_id) != len(self._ordered):
            issues.append("id index size does not match ordered command count")
        if len(self._by_mcp_name) != len(self._ordered):
            issues.append("mcp_name index size does not match ordered command count")
        if len(self._by_cli_path) != len(self._ordered):
            issues.append("cli_path index size does not match ordered command count")

        for cmd in self._ordered:
            if not cmd.mcp_name.startswith(self._tool_prefix):
                issues.append(
                    f"command '{cmd.id}' mcp_name '{cmd.mcp_name}' missing prefix '{self._tool_prefix}'"
                )
            if not cmd.cli_path:
                issues.append(f"command '{cmd.id}' has empty cli_path")
            if cmd.is_mutating and not cmd.description.startswith(WRITE_DESCRIPTION_PREFIX):
                issues.append(
                    f"mutating command '{cmd.id}' missing '{WRITE_DESCRIPTION_PREFIX}' prefix"
                )
            if self._by_mcp_name.get(cmd.mcp_name) is not cmd:
                issues.append(f"command '{cmd.id}' mcp_name index mismatch")
            if self._by_cli_path.get(cmd.cli_path) is not cmd:
                issues.append(f"command '{cmd.id}' cli_path index mismatch")

        report = ParityReport(
            ok=len(issues) == 0,
            command_count=len(self._ordered),
            issues=tuple(issues),
        )
        if strict and not report.ok:
            raise ParityViolationError(report.issues)
        return report

    def execute(
        self,
        command: RegisteredCommand[TCtx],
        raw_input: JsonObject,
        ctx: TCtx,
        *,
        transport: TransportKind,
        read_only: bool = False,
        request_id: str | None = None,
        audit_writer: AuditWriter | None = None,
        actor: str | None = None,
    ) -> ExecutionResult[JsonValue]:
        """Single canonical execution pipeline shared by MCP and CLI adapters."""
        req_id = request_id if request_id else str(uuid.uuid4())
        started = time.perf_counter()

        try:
            if read_only and command.is_mutating:
                raise ReadOnlyViolationError(command.id, command.operation)

            coerced_input = coerce_json_object(raw_input)
            output = command.invoke(coerced_input, ctx)
            duration_ms = (time.perf_counter() - started) * 1000.0

            if audit_writer is not None:
                audit_writer.write(
                    AuditRecord.create(
                        request_id=req_id,
                        command_id=command.id,
                        transport=transport,
                        operation=command.operation,
                        read_only=read_only,
                        success=True,
                        duration_ms=duration_ms,
                        actor=actor,
                    )
                )

            return ExecutionResult[JsonValue](
                command_id=command.id,
                request_id=req_id,
                transport=transport,
                operation=command.operation,
                read_only=read_only,
                output=output,
                duration_ms=round(duration_ms, 3),
            )
        except Exception as exc:
            duration_ms = (time.perf_counter() - started) * 1000.0
            error_code = exc.code if isinstance(exc, McpKitError) else type(exc).__name__
            if audit_writer is not None:
                audit_writer.write(
                    AuditRecord.create(
                        request_id=req_id,
                        command_id=command.id,
                        transport=transport,
                        operation=command.operation,
                        read_only=read_only,
                        success=False,
                        duration_ms=duration_ms,
                        error_code=error_code,
                        error_message=str(exc),
                        actor=actor,
                    )
                )
            raise
