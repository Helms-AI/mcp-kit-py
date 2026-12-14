"""MCP stdio JSON-RPC 2.0 server and optional official mcp SDK adapter."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import BinaryIO, Callable, Generic, Literal, Protocol, TypeAlias, runtime_checkable

from .audit import AuditWriter
from .command import CommandRegistry
from .compaction import CompactionBudget
from .types import (
    CommandNotFoundError,
    JsonObject,
    JsonValue,
    McpKitError,
    ProtocolFramingError,
    ReadOnlyViolationError,
    TCtx,
    ValidationError,
    coerce_json_object,
)

FramingMode: TypeAlias = Literal["auto", "content-length", "ndjson"]
DetectedFraming: TypeAlias = Literal["content-length", "ndjson"]
JsonRpcId: TypeAlias = str | int | None

JSONRPC_VERSION: str = "2.0"
ERR_PARSE_ERROR: int = -32700
ERR_INVALID_REQUEST: int = -32600
ERR_METHOD_NOT_FOUND: int = -32601
ERR_INVALID_PARAMS: int = -32602
ERR_INTERNAL_ERROR: int = -32603


@dataclass(frozen=True)
class McpServerConfig:
    """Configuration for McpStdioServer."""

    name: str
    version: str
    protocol_version: str = "2024-11-05"
    read_only: bool = False
    framing: FramingMode = "auto"
    compaction: CompactionBudget | None = None
    audit_writer: AuditWriter | None = None
    actor: str | None = None


def encode_frame(payload: JsonObject, framing: DetectedFraming) -> bytes:
    """Encode a JSON-RPC response using Content-Length or NDJSON framing."""
    body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if framing == "ndjson":
        return body + b"\n"
    header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
    return header + body


def read_frame(stream: BinaryIO) -> tuple[JsonObject, DetectedFraming] | None:
    """Read a single JSON-RPC message supporting both Content-Length and NDJSON framing.

    Returns ``None`` cleanly on EOF.
    """
    while True:
        first_line = stream.readline()
        if not first_line:
            return None
        stripped = first_line.strip()
        if not stripped:
            continue

        if stripped.startswith(b"{"):
            try:
                parsed: object = json.loads(stripped.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ProtocolFramingError(f"Invalid NDJSON frame: {exc}") from exc
            return coerce_json_object(parsed), "ndjson"

        # Parse HTTP-style headers (Content-Length framing)
        content_length: int | None = None
        header_lines: list[bytes] = [first_line]
        while True:
            next_line = stream.readline()
            if not next_line:
                raise ProtocolFramingError("Unexpected EOF while reading frame headers")
            if next_line in (b"\r\n", b"\n"):
                break
            header_lines.append(next_line)

        for raw_header in header_lines:
            try:
                decoded = raw_header.decode("ascii").strip()
            except UnicodeDecodeError as exc:
                raise ProtocolFramingError("Non-ASCII header in Content-Length frame") from exc
            if ":" not in decoded:
                raise ProtocolFramingError(f"Malformed header line: '{decoded}'")
            key, val = decoded.split(":", 1)
            if key.strip().lower() == "content-length":
                try:
                    content_length = int(val.strip())
                except ValueError as exc:
                    raise ProtocolFramingError(
                        f"Invalid Content-Length header value: '{val.strip()}'"
                    ) from exc

        if content_length is None or content_length < 0:
            raise ProtocolFramingError("Missing or negative Content-Length header")

        body = stream.read(content_length)
        if len(body) < content_length:
            raise ProtocolFramingError(
                f"Incomplete frame body: expected {content_length} bytes, got {len(body)}"
            )
        try:
            parsed_body: object = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProtocolFramingError(f"Invalid JSON body: {exc}") from exc
        return coerce_json_object(parsed_body), "content-length"


def _error_response(req_id: JsonRpcId, code: int, message: str) -> JsonObject:
    return {
        "jsonrpc": JSONRPC_VERSION,
        "id": req_id,
        "error": {
            "code": code,
            "message": message,
        },
    }


def _result_response(req_id: JsonRpcId, result: JsonObject) -> JsonObject:
    return {
        "jsonrpc": JSONRPC_VERSION,
        "id": req_id,
        "result": result,
    }


def _extract_id(payload: JsonObject) -> tuple[bool, JsonRpcId]:
    if "id" not in payload:
        return False, None
    raw_id = payload["id"]
    if raw_id is None or isinstance(raw_id, (str, int)) and not isinstance(raw_id, bool):
        return True, raw_id
    raise ValidationError("JSON-RPC id must be string, integer, or null")


class McpStdioServer(Generic[TCtx]):
    """Zero-dependency MCP stdio JSON-RPC 2.0 server backed by CommandRegistry."""

    def __init__(self, registry: CommandRegistry[TCtx], config: McpServerConfig) -> None:
        self._registry = registry
        self._config = config

    @property
    def config(self) -> McpServerConfig:
        return self._config

    def handle_message(self, payload: JsonObject, ctx: TCtx) -> JsonObject | None:
        """Process a single JSON-RPC 2.0 request/notification message."""
        try:
            has_id, req_id = _extract_id(payload)
        except ValidationError as exc:
            return _error_response(None, ERR_INVALID_REQUEST, exc.message)

        if payload.get("jsonrpc") != JSONRPC_VERSION:
            if not has_id:
                return None
            return _error_response(req_id, ERR_INVALID_REQUEST, "jsonrpc must be '2.0'")

        method = payload.get("method")
        if not isinstance(method, str) or not method:
            if not has_id:
                return None
            return _error_response(req_id, ERR_INVALID_REQUEST, "method must be a non-empty string")

        # Notifications have no id and expect no response.
        if not has_id:
            return None

        if method == "initialize":
            return _result_response(
                req_id,
                {
                    "protocolVersion": self._config.protocol_version,
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": self._config.name,
                        "version": self._config.version,
                    },
                },
            )

        if method == "ping":
            return _result_response(req_id, {})

        if method == "tools/list":
            tools: list[JsonValue] = [
                cmd.to_mcp_tool(read_only=self._config.read_only)
                for cmd in self._registry.list_commands(read_only=self._config.read_only)
            ]
            return _result_response(req_id, {"tools": tools})

        if method == "tools/call":
            return self._handle_tool_call(req_id, payload.get("params"), ctx)

        return _error_response(req_id, ERR_METHOD_NOT_FOUND, f"Method not found: '{method}'")

    def _handle_tool_call(
        self,
        req_id: JsonRpcId,
        params: JsonValue,
        ctx: TCtx,
    ) -> JsonObject:
        if not isinstance(params, dict):
            return _error_response(req_id, ERR_INVALID_PARAMS, "tools/call params must be an object")

        tool_name = params.get("name")
        if not isinstance(tool_name, str) or not tool_name:
            return _error_response(req_id, ERR_INVALID_PARAMS, "tools/call requires string 'name'")

        raw_args = params.get("arguments", {})
        if raw_args is None:
            raw_args = {}
        if not isinstance(raw_args, dict):
            return _error_response(
                req_id, ERR_INVALID_PARAMS, "tools/call 'arguments' must be an object"
            )

        try:
            command = self._registry.get_by_mcp_name(tool_name)
        except CommandNotFoundError as exc:
            return _error_response(req_id, ERR_INVALID_PARAMS, exc.message)

        request_id_str = str(req_id) if req_id is not None else None
        try:
            execution = self._registry.execute(
                command,
                raw_args,
                ctx,
                transport="mcp",
                read_only=self._config.read_only,
                request_id=request_id_str,
                audit_writer=self._config.audit_writer,
                actor=self._config.actor,
            )
            if self._config.compaction is not None:
                compacted = self._config.compaction.compact_json(execution.output)
                text_body = compacted.text
            else:
                text_body = json.dumps(execution.output, indent=2, sort_keys=True)

            return _result_response(
                req_id,
                {
                    "content": [{"type": "text", "text": text_body}],
                    "isError": False,
                },
            )
        except (ReadOnlyViolationError, ValidationError, McpKitError) as exc:
            return _result_response(
                req_id,
                {
                    "content": [{"type": "text", "text": json.dumps(exc.to_json(), sort_keys=True)}],
                    "isError": True,
                },
            )
        except Exception as exc:
            return _result_response(
                req_id,
                {
                    "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                    "isError": True,
                },
            )

    def serve(self, ctx: TCtx, stdin: BinaryIO, stdout: BinaryIO) -> int:
        """Serve JSON-RPC messages from stdin to stdout until EOF.

        Returns the number of frames processed.
        """
        processed = 0
        while True:
            try:
                frame = read_frame(stdin)
            except ProtocolFramingError as exc:
                out_framing: DetectedFraming = (
                    "ndjson" if self._config.framing == "ndjson" else "content-length"
                )
                err = _error_response(None, ERR_PARSE_ERROR, exc.message)
                stdout.write(encode_frame(err, out_framing))
                stdout.flush()
                return processed

            if frame is None:
                return processed

            payload, detected = frame
            processed += 1
            response = self.handle_message(payload, ctx)
            if response is not None:
                out_mode: DetectedFraming = (
                    detected if self._config.framing == "auto" else self._config.framing
                )
                stdout.write(encode_frame(response, out_mode))
                stdout.flush()


@runtime_checkable
class McpSdkRegistrar(Protocol):
    """Minimal structural protocol for integrating with the official `mcp` Python SDK."""

    def add_tool(
        self,
        name: str,
        description: str,
        input_schema: JsonObject,
        handler: Callable[[JsonObject], JsonValue],
    ) -> None:
        ...


def register_with_mcp_sdk(
    registrar: McpSdkRegistrar,
    registry: CommandRegistry[TCtx],
    ctx_factory: Callable[[], TCtx],
    *,
    read_only: bool = False,
    audit_writer: AuditWriter | None = None,
    actor: str | None = None,
) -> int:
    """Register all permitted CommandRegistry commands onto an external MCP SDK adapter.

    Returns the number of tools registered.
    """
    commands = registry.list_commands(read_only=read_only)
    for cmd in commands:
        def _make_handler(bound_cmd_id: str) -> Callable[[JsonObject], JsonValue]:
            def _invoke(arguments: JsonObject) -> JsonValue:
                bound = registry.get_by_id(bound_cmd_id)
                result = registry.execute(
                    bound,
                    arguments,
                    ctx_factory(),
                    transport="mcp",
                    read_only=read_only,
                    audit_writer=audit_writer,
                    actor=actor,
                )
                return result.output

            return _invoke

        registrar.add_tool(
            name=cmd.mcp_name,
            description=cmd.effective_description(read_only=read_only),
            input_schema=cmd.input_schema,
            handler=_make_handler(cmd.id),
        )
    return len(commands)
