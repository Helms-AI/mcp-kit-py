"""Strict core types, protocols, and error hierarchy for Helms AI MCP Kit."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Generic, Literal, Mapping, Protocol, Sequence, TypeAlias, TypeVar, runtime_checkable

JsonPrimitive: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonPrimitive | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]
JsonArray: TypeAlias = list[JsonValue]

OperationKind: TypeAlias = Literal["read", "write", "destructive"]
TransportKind: TypeAlias = Literal["mcp", "cli"]

TIn = TypeVar("TIn")
TIn_co = TypeVar("TIn_co", covariant=True)
TIn_contra = TypeVar("TIn_contra", contravariant=True)
TOut = TypeVar("TOut")
TOut_co = TypeVar("TOut_co", covariant=True)
TOut_contra = TypeVar("TOut_contra", contravariant=True)
TCtx = TypeVar("TCtx")
TCtx_contra = TypeVar("TCtx_contra", contravariant=True)


def coerce_json_value(value: object) -> JsonValue:
    """Validate and coerce an arbitrary deserialized object into a strict JsonValue."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, list):
        return [coerce_json_value(item) for item in value]
    if isinstance(value, tuple):
        return [coerce_json_value(item) for item in value]
    if isinstance(value, Mapping):
        result: JsonObject = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValidationError(f"JSON object keys must be strings, got {type(k).__name__}")
            result[k] = coerce_json_value(v)
        return result
    raise ValidationError(f"Value of type {type(value).__name__} is not JSON-serializable")


def coerce_json_object(value: object) -> JsonObject:
    """Validate and coerce an arbitrary deserialized object into a strict JsonObject."""
    coerced = coerce_json_value(value)
    if not isinstance(coerced, dict):
        raise ValidationError(f"Expected JSON object, got {type(coerced).__name__}")
    return coerced


class McpKitError(Exception):
    """Base error for all Helms AI MCP Kit runtime errors."""

    def __init__(self, code: str, message: str, *, details: JsonObject | None = None) -> None:
        super().__init__(message)
        self.code: str = code
        self.message: str = message
        self.details: JsonObject = details if details is not None else {}

    def to_json(self) -> JsonObject:
        payload: JsonObject = {
            "code": self.code,
            "message": self.message,
        }
        if self.details:
            payload["details"] = self.details
        return payload


class ValidationError(McpKitError):
    """Raised when command input or JSON schema payload validation fails."""

    def __init__(self, message: str, *, details: JsonObject | None = None) -> None:
        super().__init__("VALIDATION_ERROR", message, details=details)


class ReadOnlyViolationError(McpKitError):
    """Raised when a mutating command is invoked while read-only mode is active."""

    def __init__(self, command_id: str, operation: OperationKind) -> None:
        super().__init__(
            "READ_ONLY_VIOLATION",
            f"Command '{command_id}' ({operation}) is blocked in read-only mode.",
            details={"commandId": command_id, "operation": operation},
        )


class CommandNotFoundError(McpKitError):
    """Raised when a requested command cannot be resolved by id, MCP name, or CLI path."""

    def __init__(self, identifier: str) -> None:
        super().__init__(
            "COMMAND_NOT_FOUND",
            f"Unknown command: '{identifier}'.",
            details={"identifier": identifier},
        )


class RegistrationError(McpKitError):
    """Raised when a CommandSpec violates registry invariants."""

    def __init__(self, message: str, *, details: JsonObject | None = None) -> None:
        super().__init__("REGISTRATION_ERROR", message, details=details)


class ParityViolationError(McpKitError):
    """Raised when CommandRegistry.verify_parity(strict=True) detects contract drift."""

    def __init__(self, issues: Sequence[str]) -> None:
        issue_list: list[JsonValue] = [str(item) for item in issues]
        super().__init__(
            "PARITY_VIOLATION",
            "Command registry parity check failed: " + "; ".join(issues),
            details={"issues": issue_list},
        )
        self.issues: tuple[str, ...] = tuple(issues)


class KubernetesEnvironmentError(McpKitError):
    """Raised when a local-only runtime detects execution inside a Kubernetes pod."""

    def __init__(self, reason: str) -> None:
        super().__init__(
            "KUBERNETES_ENVIRONMENT_FORBIDDEN",
            f"Refusing to run inside Kubernetes environment: {reason}",
            details={"reason": reason},
        )


class ProtocolFramingError(McpKitError):
    """Raised when MCP stdio transport framing is malformed."""

    def __init__(self, message: str) -> None:
        super().__init__("PROTOCOL_FRAMING_ERROR", message)


@dataclass(frozen=True)
class ToolAnnotations:
    """MCP tool behavioral annotations aligned with the MCP specification."""

    read_only_hint: bool
    destructive_hint: bool
    idempotent_hint: bool = False
    open_world_hint: bool = False

    def to_mcp_dict(self) -> JsonObject:
        return {
            "readOnlyHint": self.read_only_hint,
            "destructiveHint": self.destructive_hint,
            "idempotentHint": self.idempotent_hint,
            "openWorldHint": self.open_world_hint,
        }


@runtime_checkable
class CommandInputValidator(Protocol[TIn_co]):
    """Strategy protocol that validates raw JSON input into a typed command input."""

    def validate(self, raw: JsonObject) -> TIn_co:
        """Validate and parse raw input or raise ValidationError / ValueError."""
        ...


@runtime_checkable
class CommandOutputSerializer(Protocol[TOut_contra]):
    """Strategy protocol that serializes a typed command output into strict JSON."""

    def serialize(self, output: TOut_contra) -> JsonValue:
        """Convert typed command output to a JsonValue."""
        ...


@runtime_checkable
class CommandHandler(Protocol[TIn_contra, TOut_co, TCtx_contra]):
    """Command handler protocol shared by both MCP and CLI transports."""

    def __call__(self, inp: TIn_contra, ctx: TCtx_contra) -> TOut_co:
        """Execute the command using validated input and typed context."""
        ...


@dataclass(frozen=True)
class ExecutionResult(Generic[TOut]):
    """Canonical result envelope returned by CommandRegistry.execute."""

    command_id: str
    request_id: str
    transport: TransportKind
    operation: OperationKind
    read_only: bool
    output: TOut
    duration_ms: float
    truncated: bool = False
    metadata: JsonObject = field(default_factory=dict)
