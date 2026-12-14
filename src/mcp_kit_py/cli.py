"""In-process CLI dispatcher sharing the exact CommandRegistry execution pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Sequence

from .audit import AuditWriter
from .command import CommandRegistry, RegisteredCommand
from .compaction import CompactionBudget
from .types import (
    CommandNotFoundError,
    JsonObject,
    JsonValue,
    McpKitError,
    TCtx,
    ValidationError,
    coerce_json_object,
    coerce_json_value,
)


@dataclass(frozen=True)
class CliOptions:
    """Execution options for dispatch_cli."""

    read_only: bool = False
    audit_writer: AuditWriter | None = None
    compaction: CompactionBudget | None = None
    actor: str | None = None
    request_id: str | None = None


@dataclass(frozen=True)
class CliDispatchResult:
    """Structured result returned by dispatch_cli."""

    exit_code: int
    stdout: str
    stderr: str
    data: JsonValue | None = None


def _coerce_cli_scalar(raw: str) -> JsonValue:
    """Parse CLI flag string into a typed JSON scalar when unambiguous."""
    lowered = raw.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered == "null":
        return None
    if (raw.startswith("{") and raw.endswith("}")) or (raw.startswith("[") and raw.endswith("]")):
        try:
            parsed: object = json.loads(raw)
            return coerce_json_value(parsed)
        except json.JSONDecodeError:
            return raw
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _normalize_flag_name(flag: str) -> str:
    return flag.lstrip("-").replace("-", "_")


def parse_cli_args(tokens: Sequence[str]) -> tuple[JsonObject, bool, bool]:
    """Parse CLI flag tokens into ``(payload, read_only_flag, help_requested)``.

    Supports:
    - ``--json <json-object>`` or ``--json=<json-object>``
    - ``--flag value`` and ``--flag=value``
    - boolean ``--flag`` (True) and ``--no-flag`` (False)
    - ``--read-only``
    - ``--help`` / ``-h``
    """
    payload: JsonObject = {}
    read_only_flag = False
    help_requested = False

    idx = 0
    total = len(tokens)
    while idx < total:
        token = tokens[idx]
        if token in ("-h", "--help"):
            help_requested = True
            idx += 1
            continue
        if token == "--read-only":
            read_only_flag = True
            idx += 1
            continue
        if not token.startswith("--"):
            raise ValidationError(f"Unexpected positional argument: '{token}'")

        if "=" in token:
            raw_key, raw_val = token.split("=", 1)
            key = _normalize_flag_name(raw_key)
            if key == "json":
                payload.update(_parse_json_payload(raw_val))
            elif key == "read_only":
                parsed_ro = _coerce_cli_scalar(raw_val)
                if not isinstance(parsed_ro, bool):
                    raise ValidationError("--read-only must be a boolean")
                read_only_flag = parsed_ro
            else:
                payload[key] = _coerce_cli_scalar(raw_val)
            idx += 1
            continue

        if token == "--json":
            if idx + 1 >= total:
                raise ValidationError("--json requires a JSON object argument")
            payload.update(_parse_json_payload(tokens[idx + 1]))
            idx += 2
            continue

        if token.startswith("--no-") and len(token) > 5:
            key = _normalize_flag_name(token[5:])
            payload[key] = False
            idx += 1
            continue

        key = _normalize_flag_name(token)
        if not key:
            raise ValidationError("Empty flag name '--' is not allowed")

        if idx + 1 < total and not tokens[idx + 1].startswith("--"):
            payload[key] = _coerce_cli_scalar(tokens[idx + 1])
            idx += 2
        else:
            payload[key] = True
            idx += 1

    return payload, read_only_flag, help_requested


def _parse_json_payload(raw: str) -> JsonObject:
    try:
        parsed: object = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Invalid --json payload: {exc}") from exc
    return coerce_json_object(parsed)


def _match_command(
    registry: CommandRegistry[TCtx],
    argv: Sequence[str],
) -> tuple[RegisteredCommand[TCtx] | None, Sequence[str]]:
    """Find the longest matching cli_path prefix in argv."""
    positional_end = 0
    while positional_end < len(argv) and not argv[positional_end].startswith("-"):
        positional_end += 1

    for length in range(positional_end, 0, -1):
        candidate = tuple(argv[:length])
        try:
            cmd = registry.get_by_cli_path(candidate)
            return cmd, argv[length:]
        except CommandNotFoundError:
            continue
    return None, argv


def _format_global_help(registry: CommandRegistry[TCtx], *, read_only: bool) -> str:
    lines: list[str] = ["Available commands:"]
    for cmd in registry.list_commands(read_only=read_only):
        path = " ".join(cmd.cli_path)
        desc = cmd.effective_description(read_only=read_only)
        lines.append(f"  {path:<24} {desc}")
    return "\n".join(lines) + "\n"


def _format_command_help(cmd: RegisteredCommand[TCtx], *, read_only: bool) -> str:
    path = " ".join(cmd.cli_path)
    desc = cmd.effective_description(read_only=read_only)
    schema = json.dumps(cmd.input_schema, indent=2, sort_keys=True)
    return f"Command: {path}\nMCP Tool: {cmd.mcp_name}\nOperation: {cmd.operation}\n\n{desc}\n\nInput Schema:\n{schema}\n"


def dispatch_cli(
    registry: CommandRegistry[TCtx],
    argv: Sequence[str],
    ctx: TCtx,
    options: CliOptions | None = None,
) -> CliDispatchResult:
    """Dispatch CLI arguments through the canonical CommandRegistry execution pipeline."""
    opts = options if options is not None else CliOptions()

    if not argv or (len(argv) == 1 and argv[0] in ("-h", "--help")):
        return CliDispatchResult(
            exit_code=0,
            stdout=_format_global_help(registry, read_only=opts.read_only),
            stderr="",
            data=None,
        )

    command, remaining = _match_command(registry, argv)
    if command is None:
        return CliDispatchResult(
            exit_code=2,
            stdout="",
            stderr=f"Unknown command: {' '.join(argv)}\n",
            data=None,
        )

    try:
        parsed_input, cli_read_only, help_requested = parse_cli_args(remaining)
    except ValidationError as exc:
        return CliDispatchResult(
            exit_code=2,
            stdout="",
            stderr=f"{exc.code}: {exc.message}\n",
            data=exc.to_json(),
        )

    effective_read_only = opts.read_only or cli_read_only
    if help_requested:
        return CliDispatchResult(
            exit_code=0,
            stdout=_format_command_help(command, read_only=effective_read_only),
            stderr="",
            data=None,
        )

    try:
        result = registry.execute(
            command,
            parsed_input,
            ctx,
            transport="cli",
            read_only=effective_read_only,
            request_id=opts.request_id,
            audit_writer=opts.audit_writer,
            actor=opts.actor,
        )
        if opts.compaction is not None:
            compacted = opts.compaction.compact_json(result.output)
            rendered = compacted.text + "\n"
        else:
            rendered = json.dumps(result.output, indent=2, sort_keys=True) + "\n"
        return CliDispatchResult(
            exit_code=0,
            stdout=rendered,
            stderr="",
            data=result.output,
        )
    except McpKitError as exc:
        return CliDispatchResult(
            exit_code=1,
            stdout="",
            stderr=f"{exc.code}: {exc.message}\n",
            data=exc.to_json(),
        )
    except Exception as exc:
        return CliDispatchResult(
            exit_code=1,
            stdout="",
            stderr=f"{type(exc).__name__}: {exc}\n",
            data=None,
        )
