"""Unit tests for McpStdioServer (Content-Length & NDJSON) and MCP SDK adapter."""

from __future__ import annotations

import io
import json
import unittest
from dataclasses import dataclass
from typing import Callable

from mcp_kit_py import (
    CommandRegistry,
    CommandSpec,
    CompactionBudget,
    McpServerConfig,
    McpStdioServer,
    MemoryAuditWriter,
    NoOpValidator,
    ObjectValidator,
    ProtocolFramingError,
    encode_frame,
    read_frame,
    register_with_mcp_sdk,
)
from mcp_kit_py.types import JsonObject, JsonValue


@dataclass(frozen=True)
class Ctx:
    user: str


def _parse_get(raw: JsonObject) -> str:
    item_id = raw.get("id")
    if not isinstance(item_id, str) or not item_id:
        raise ValueError("id must be a non-empty string")
    return item_id


class _FakeMcpSdkRegistrar:
    def __init__(self) -> None:
        self.tools: dict[str, tuple[str, JsonObject, Callable[[JsonObject], JsonValue]]] = {}

    def add_tool(
        self,
        name: str,
        description: str,
        input_schema: JsonObject,
        handler: Callable[[JsonObject], JsonValue],
    ) -> None:
        self.tools[name] = (description, input_schema, handler)


def _make_registry() -> CommandRegistry[Ctx]:
    reg: CommandRegistry[Ctx] = CommandRegistry("kit")
    reg.register(
        CommandSpec(
            id="get_item",
            mcp_name="kit_get_item",
            cli_path=("item", "get"),
            description="Fetch an item.",
            read_only_description="Fetch an item (read-only).",
            operation="read",
            input_schema={"type": "object", "properties": {"id": {"type": "string"}}},
            validator=ObjectValidator(_parse_get),
            handler=lambda item_id, ctx: {"id": item_id, "user": ctx.user},
        )
    )
    reg.register(
        CommandSpec(
            id="put_item",
            mcp_name="kit_put_item",
            cli_path=("item", "put"),
            description="[WRITE] Store an item.",
            operation="write",
            input_schema={"type": "object"},
            validator=NoOpValidator(),
            handler=lambda raw, ctx: {"stored": raw, "user": ctx.user},
        )
    )
    reg.register(
        CommandSpec(
            id="explode",
            mcp_name="kit_explode",
            cli_path=("explode",),
            description="Trigger an unexpected runtime error.",
            operation="read",
            input_schema={"type": "object"},
            validator=NoOpValidator(),
            handler=lambda _raw, _ctx: (_ for _ in ()).throw(RuntimeError("boom")),
        )
    )
    return reg


class TestMcpStdioServer(unittest.TestCase):
    def test_content_length_and_ndjson_roundtrip(self) -> None:
        registry = _make_registry()
        audit = MemoryAuditWriter()
        server = McpStdioServer(
            registry,
            McpServerConfig(name="kit-server", version="0.1.0", audit_writer=audit),
        )
        ctx = Ctx(user="ryan")

        # Content-Length framed initialize + notification + ping + tools/list + tools/call
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "kit_get_item", "arguments": {"id": "abc"}},
            },
        ]
        raw_in = b"".join(encode_frame(req, "content-length") for req in requests)
        stdin = io.BytesIO(raw_in)
        stdout = io.BytesIO()

        count = server.serve(ctx, stdin, stdout)
        self.assertEqual(count, 5)

        stdout.seek(0)
        responses: list[JsonObject] = []
        while True:
            frame = read_frame(stdout)
            if frame is None:
                break
            payload, framing = frame
            self.assertEqual(framing, "content-length")
            responses.append(payload)

        # Notification produces no response -> 4 responses
        self.assertEqual(len(responses), 4)
        self.assertEqual(responses[0]["id"], 1)
        self.assertEqual(responses[1]["id"], 2)
        self.assertEqual(len(responses[2]["result"]["tools"]), 3)  # type: ignore[index,arg-type]
        call_res = responses[3]["result"]
        self.assertFalse(call_res["isError"])  # type: ignore[index]
        self.assertEqual(len(audit.records), 1)
        self.assertEqual(audit.records[0].transport, "mcp")

    def test_ndjson_and_read_only_mode_and_compaction(self) -> None:
        registry = _make_registry()
        server = McpStdioServer(
            registry,
            McpServerConfig(
                name="kit-ro",
                version="0.1.0",
                read_only=True,
                compaction=CompactionBudget(max_chars=30, truncation_marker="..."),
            ),
        )
        ctx = Ctx(user="ryan")

        raw_in = b"\n" + b"".join(
            encode_frame(req, "ndjson")
            for req in [
                {"jsonrpc": "2.0", "id": "a", "method": "tools/list"},
                {
                    "jsonrpc": "2.0",
                    "id": "b",
                    "method": "tools/call",
                    "params": {"name": "kit_put_item", "arguments": {}},
                },
                {
                    "jsonrpc": "2.0",
                    "id": "c",
                    "method": "tools/call",
                    "params": {"name": "kit_get_item", "arguments": {"id": "very-long-identifier"}},
                },
            ]
        )
        stdin = io.BytesIO(raw_in)
        stdout = io.BytesIO()
        processed = server.serve(ctx, stdin, stdout)
        self.assertEqual(processed, 3)

        lines = stdout.getvalue().decode("utf-8").strip().splitlines()
        self.assertEqual(len(lines), 3)

        list_resp = json.loads(lines[0])
        tools = list_resp["result"]["tools"]
        tool_names = [t["name"] for t in tools]
        self.assertNotIn("kit_put_item", tool_names)
        self.assertIn("kit_get_item", tool_names)
        get_tool = next(t for t in tools if t["name"] == "kit_get_item")
        self.assertEqual(get_tool["description"], "Fetch an item (read-only).")

        put_resp = json.loads(lines[1])
        self.assertTrue(put_resp["result"]["isError"])
        self.assertIn("READ_ONLY_VIOLATION", put_resp["result"]["content"][0]["text"])

        get_resp = json.loads(lines[2])
        self.assertFalse(get_resp["result"]["isError"])
        self.assertTrue(get_resp["result"]["content"][0]["text"].endswith("..."))

    def test_error_handling_and_framing_errors(self) -> None:
        registry = _make_registry()
        server = McpStdioServer(registry, McpServerConfig(name="kit", version="0.1.0"))
        self.assertEqual(server.config.name, "kit")
        ctx = Ctx(user="ryan")

        # Invalid id / jsonrpc / method / unknown method / bad params / unknown tool / runtime err
        bad_id = server.handle_message({"jsonrpc": "2.0", "id": True, "method": "ping"}, ctx)
        self.assertIsNotNone(bad_id)
        self.assertEqual(bad_id["error"]["code"], -32600)  # type: ignore[index]

        self.assertIsNone(server.handle_message({"jsonrpc": "1.0", "method": "ping"}, ctx))
        bad_ver = server.handle_message({"jsonrpc": "1.0", "id": 1, "method": "ping"}, ctx)
        self.assertEqual(bad_ver["error"]["code"], -32600)  # type: ignore[index]

        self.assertIsNone(server.handle_message({"jsonrpc": "2.0", "method": ""}, ctx))
        bad_method = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": ""}, ctx)
        self.assertEqual(bad_method["error"]["code"], -32600)  # type: ignore[index]

        not_found = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "nope"}, ctx)
        self.assertEqual(not_found["error"]["code"], -32601)  # type: ignore[index]

        bad_params = server.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": "bad"}, ctx
        )
        self.assertEqual(bad_params["error"]["code"], -32602)  # type: ignore[index]

        missing_name = server.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {}}, ctx
        )
        self.assertEqual(missing_name["error"]["code"], -32602)  # type: ignore[index]

        bad_args = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "kit_get_item", "arguments": "not-a-dict"},
            },
            ctx,
        )
        self.assertEqual(bad_args["error"]["code"], -32602)  # type: ignore[index]

        unknown_tool = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "kit_unknown", "arguments": None},
            },
            ctx,
        )
        self.assertEqual(unknown_tool["error"]["code"], -32602)  # type: ignore[index]

        exploded = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "kit_explode", "arguments": {}},
            },
            ctx,
        )
        self.assertTrue(exploded["result"]["isError"])  # type: ignore[index]
        self.assertIn("RuntimeError: boom", exploded["result"]["content"][0]["text"])  # type: ignore[index]

        # Malformed NDJSON via serve() writes parse error frame
        bad_stdout = io.BytesIO()
        server.serve(ctx, io.BytesIO(b"{bad json\n"), bad_stdout)
        self.assertIn(b"-32700", bad_stdout.getvalue())

        # Direct read_frame errors
        with self.assertRaises(ProtocolFramingError):
            read_frame(io.BytesIO(b"Content-Length: 10\r\n"))
        with self.assertRaises(ProtocolFramingError):
            read_frame(io.BytesIO(b"MalformedHeader\r\n\r\n"))
        with self.assertRaises(ProtocolFramingError):
            read_frame(io.BytesIO(b"Content-Length: abc\r\n\r\n"))
        with self.assertRaises(ProtocolFramingError):
            read_frame(io.BytesIO(b"X-Other: 1\r\n\r\n"))
        with self.assertRaises(ProtocolFramingError):
            read_frame(io.BytesIO(b"Content-Length: 50\r\n\r\n{}"))
        with self.assertRaises(ProtocolFramingError):
            read_frame(io.BytesIO(b"Content-Length: 4\r\n\r\n{bad"))
        with self.assertRaises(ProtocolFramingError):
            read_frame(io.BytesIO(b"\xff\xfe\r\n\r\n"))

    def test_register_with_mcp_sdk(self) -> None:
        registry = _make_registry()
        registrar = _FakeMcpSdkRegistrar()
        audit = MemoryAuditWriter()

        count = register_with_mcp_sdk(
            registrar,
            registry,
            lambda: Ctx(user="sdk-user"),
            read_only=True,
            audit_writer=audit,
        )
        self.assertEqual(count, 2)
        self.assertNotIn("kit_put_item", registrar.tools)
        desc, _schema, handler = registrar.tools["kit_get_item"]
        self.assertEqual(desc, "Fetch an item (read-only).")
        self.assertEqual(handler({"id": "42"}), {"id": "42", "user": "sdk-user"})
        self.assertEqual(len(audit.records), 1)


if __name__ == "__main__":
    unittest.main()
