"""Helms AI MCP Kit for Python — unified MCP / CLI -> API runtime."""

from __future__ import annotations

from .audit import AuditRecord, AuditWriter, JsonlAuditWriter, MemoryAuditWriter
from .cli import CliDispatchResult, CliOptions, dispatch_cli, parse_cli_args
from .command import (
    WRITE_DESCRIPTION_PREFIX,
    CommandRegistry,
    CommandSpec,
    NoOpValidator,
    ObjectValidator,
    ParityReport,
    PydanticModelClass,
    PydanticValidator,
    RegisteredCommand,
)
from .compaction import CompactionBudget, CompactionResult
from .guards import (
    READ_ONLY_HEADER,
    REQUEST_ID_HEADER,
    assert_not_in_kubernetes,
    extract_request_id,
    is_read_only_header,
)
from .health import HealthCheckFn, HealthRegistry, HealthReport, HealthStatus, ProbeResult
from .mcp_server import (
    FramingMode,
    McpSdkRegistrar,
    McpServerConfig,
    McpStdioServer,
    encode_frame,
    read_frame,
    register_with_mcp_sdk,
)
from .types import (
    CommandHandler,
    CommandInputValidator,
    CommandNotFoundError,
    CommandOutputSerializer,
    ExecutionResult,
    JsonArray,
    JsonObject,
    JsonPrimitive,
    JsonValue,
    KubernetesEnvironmentError,
    McpKitError,
    OperationKind,
    ParityViolationError,
    ProtocolFramingError,
    ReadOnlyViolationError,
    RegistrationError,
    ToolAnnotations,
    TransportKind,
    ValidationError,
    coerce_json_object,
    coerce_json_value,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # Audit
    "AuditRecord",
    "AuditWriter",
    "JsonlAuditWriter",
    "MemoryAuditWriter",
    # CLI
    "CliDispatchResult",
    "CliOptions",
    "dispatch_cli",
    "parse_cli_args",
    # Command & Registry
    "WRITE_DESCRIPTION_PREFIX",
    "CommandRegistry",
    "CommandSpec",
    "NoOpValidator",
    "ObjectValidator",
    "ParityReport",
    "PydanticModelClass",
    "PydanticValidator",
    "RegisteredCommand",
    # Compaction
    "CompactionBudget",
    "CompactionResult",
    # Guards
    "READ_ONLY_HEADER",
    "REQUEST_ID_HEADER",
    "assert_not_in_kubernetes",
    "extract_request_id",
    "is_read_only_header",
    # Health
    "HealthCheckFn",
    "HealthRegistry",
    "HealthReport",
    "HealthStatus",
    "ProbeResult",
    # MCP Server
    "FramingMode",
    "McpSdkRegistrar",
    "McpServerConfig",
    "McpStdioServer",
    "encode_frame",
    "read_frame",
    "register_with_mcp_sdk",
    # Types & Errors
    "CommandHandler",
    "CommandInputValidator",
    "CommandNotFoundError",
    "CommandOutputSerializer",
    "ExecutionResult",
    "JsonArray",
    "JsonObject",
    "JsonPrimitive",
    "JsonValue",
    "KubernetesEnvironmentError",
    "McpKitError",
    "OperationKind",
    "ParityViolationError",
    "ProtocolFramingError",
    "ReadOnlyViolationError",
    "RegistrationError",
    "ToolAnnotations",
    "TransportKind",
    "ValidationError",
    "coerce_json_object",
    "coerce_json_value",
]
