"""Unit tests for CLI argument parsing and dispatch_cli."""

from __future__ import annotations

import json
import unittest
from dataclasses import dataclass

from mcp_kit_py import (
    CliOptions,
    CommandRegistry,
    CommandSpec,
    CompactionBudget,
    MemoryAuditWriter,
    NoOpValidator,
    ObjectValidator,
    ValidationError,
    dispatch_cli,
    parse_cli_args,
)
from mcp_kit_py.types import JsonObject


@dataclass(frozen=True)
class Ctx:
    env: str


def _parse_search(raw: JsonObject) -> JsonObject:
    query = raw.get("query")
    if not isinstance(query, str) or not query:
        raise ValueError("query must be a non-empty string")
    return raw


def _make_registry() -> CommandRegistry[Ctx]:
    reg: CommandRegistry[Ctx] = CommandRegistry("cli")
    reg.register(
        CommandSpec(
            id="items_search",
            mcp_name="cli_items_search",
            cli_path=("items", "search"),
            description="Search items.",
            read_only_description="Search items (read-only).",
            operation="read",
            input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
            validator=ObjectValidator(_parse_search),
            handler=lambda inp, ctx: {"env": ctx.env, "params": inp},
        )
    )
    reg.register(
        CommandSpec(
            id="items_create",
            mcp_name="cli_items_create",
            cli_path=("items", "create"),
            description="[WRITE] Create an item.",
            operation="write",
            input_schema={"type": "object"},
            validator=NoOpValidator(),
            handler=lambda inp, ctx: {"created": inp, "env": ctx.env},
        )
    )
    reg.register(
        CommandSpec(
            id="crash",
            mcp_name="cli_crash",
            cli_path=("crash",),
            description="Raise an unhandled exception.",
            operation="read",
            input_schema={"type": "object"},
            validator=NoOpValidator(),
            handler=lambda _inp, _ctx: (_ for _ in ()).throw(RuntimeError("cli crash")),
        )
    )
    return reg


class TestCliDispatcher(unittest.TestCase):
    def test_parse_cli_args_variants(self) -> None:
        payload, ro, help_flag = parse_cli_args(
            [
                "--json",
                '{"query":"base","limit":5}',
                "--limit=10",
                "--ratio",
                "1.5",
                "--verbose",
                "--no-cache",
                "--empty",
                "null",
                "--flag-bool",
                "false",
                "--tags",
                '["a","b"]',
                "--bad-json-brace",
                "{not-json}",
                "--read-only",
                "-h",
            ]
        )
        self.assertEqual(payload["query"], "base")
        self.assertEqual(payload["limit"], 10)
        self.assertEqual(payload["ratio"], 1.5)
        self.assertTrue(payload["verbose"])
        self.assertFalse(payload["cache"])
        self.assertIsNone(payload["empty"])
        self.assertFalse(payload["flag_bool"])
        self.assertEqual(payload["tags"], ["a", "b"])
        self.assertEqual(payload["bad_json_brace"], "{not-json}")
        self.assertTrue(ro)
        self.assertTrue(help_flag)

        payload2, ro2, _ = parse_cli_args(['--json={"a":1}', "--read-only=false"])
        self.assertEqual(payload2, {"a": 1})
        self.assertFalse(ro2)

    def test_parse_cli_args_errors(self) -> None:
        with self.assertRaises(ValidationError):
            parse_cli_args(["extra-positional"])
        with self.assertRaises(ValidationError):
            parse_cli_args(["--json"])
        with self.assertRaises(ValidationError):
            parse_cli_args(["--json", "{bad"])
        with self.assertRaises(ValidationError):
            parse_cli_args(["--read-only=notabool"])
        with self.assertRaises(ValidationError):
            parse_cli_args(["--"])

    def test_dispatch_cli_happy_paths_and_help(self) -> None:
        reg = _make_registry()
        ctx = Ctx(env="staging")
        audit = MemoryAuditWriter()

        # Global help
        help_res = dispatch_cli(reg, [], ctx, options=CliOptions(read_only=True))
        self.assertEqual(help_res.exit_code, 0)
        self.assertIn("items search", help_res.stdout)
        self.assertNotIn("items create", help_res.stdout)

        # Command help
        cmd_help = dispatch_cli(reg, ["items", "search", "--help"], ctx)
        self.assertEqual(cmd_help.exit_code, 0)
        self.assertIn("MCP Tool: cli_items_search", cmd_help.stdout)

        # Normal execution with audit and compaction
        res = dispatch_cli(
            reg,
            ["items", "search", "--query", "widgets", "--limit", "3"],
            ctx,
            options=CliOptions(
                audit_writer=audit,
                compaction=CompactionBudget(max_chars=500),
                actor="dev",
                request_id="cli-1",
            ),
        )
        self.assertEqual(res.exit_code, 0)
        parsed = json.loads(res.stdout)
        self.assertEqual(parsed["env"], "staging")
        self.assertEqual(parsed["params"], {"query": "widgets", "limit": 3})
        self.assertEqual(len(audit.records), 1)
        self.assertEqual(audit.records[0].transport, "cli")

    def test_dispatch_cli_errors_and_read_only_guard(self) -> None:
        reg = _make_registry()
        ctx = Ctx(env="prod")
        audit = MemoryAuditWriter()

        # Unknown command
        unknown = dispatch_cli(reg, ["does", "not", "exist"], ctx)
        self.assertEqual(unknown.exit_code, 2)
        self.assertIn("Unknown command", unknown.stderr)

        # Arg parse error
        bad_args = dispatch_cli(reg, ["items", "search", "--json", "not-json"], ctx)
        self.assertEqual(bad_args.exit_code, 2)
        self.assertIn("VALIDATION_ERROR", bad_args.stderr)

        # Validation error inside handler/validator
        bad_val = dispatch_cli(reg, ["items", "search"], ctx, options=CliOptions(audit_writer=audit))
        self.assertEqual(bad_val.exit_code, 1)
        self.assertIn("VALIDATION_ERROR", bad_val.stderr)

        # Read-only block via CLI flag
        blocked = dispatch_cli(
            reg,
            ["items", "create", "--name", "foo", "--read-only"],
            ctx,
            options=CliOptions(audit_writer=audit),
        )
        self.assertEqual(blocked.exit_code, 1)
        self.assertIn("READ_ONLY_VIOLATION", blocked.stderr)
        self.assertEqual(audit.records[-1].error_code, "READ_ONLY_VIOLATION")

        # Unhandled exception
        crashed = dispatch_cli(reg, ["crash"], ctx)
        self.assertEqual(crashed.exit_code, 1)
        self.assertIn("RuntimeError: cli crash", crashed.stderr)


if __name__ == "__main__":
    unittest.main()
