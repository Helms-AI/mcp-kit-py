"""Unit tests for types, runtime guards, audit writers, health probes, and compaction."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

from mcp_kit_py import (
    READ_ONLY_HEADER,
    REQUEST_ID_HEADER,
    AuditRecord,
    CompactionBudget,
    HealthRegistry,
    JsonlAuditWriter,
    KubernetesEnvironmentError,
    McpKitError,
    MemoryAuditWriter,
    ProbeResult,
    ValidationError,
    assert_not_in_kubernetes,
    coerce_json_object,
    coerce_json_value,
    extract_request_id,
    is_read_only_header,
)


class TestTypesAndCoercion(unittest.TestCase):
    def test_coerce_json_value_primitives_and_containers(self) -> None:
        self.assertIsNone(coerce_json_value(None))
        self.assertEqual(coerce_json_value("ok"), "ok")
        self.assertEqual(coerce_json_value(42), 42)
        self.assertEqual(coerce_json_value(3.14), 3.14)
        self.assertTrue(coerce_json_value(True))
        self.assertEqual(coerce_json_value((1, "a")), [1, "a"])
        self.assertEqual(coerce_json_value([{"k": [1, 2]}]), [{"k": [1, 2]}])

    def test_coerce_json_value_rejects_invalid_keys_and_types(self) -> None:
        with self.assertRaises(ValidationError):
            coerce_json_value({1: "bad-key"})
        with self.assertRaises(ValidationError):
            coerce_json_value(object())
        with self.assertRaises(ValidationError):
            coerce_json_object(["not", "an", "object"])

    def test_mcp_kit_error_to_json(self) -> None:
        plain = McpKitError("CUSTOM", "boom")
        self.assertEqual(plain.to_json(), {"code": "CUSTOM", "message": "boom"})
        with_details = McpKitError("CUSTOM", "boom", details={"field": "x"})
        self.assertEqual(
            with_details.to_json(),
            {"code": "CUSTOM", "message": "boom", "details": {"field": "x"}},
        )


class TestGuards(unittest.TestCase):
    def test_constants(self) -> None:
        self.assertEqual(READ_ONLY_HEADER, "x-mcp-read-only")
        self.assertEqual(REQUEST_ID_HEADER, "x-request-id")

    def test_is_read_only_header(self) -> None:
        self.assertFalse(is_read_only_header({}))
        self.assertFalse(is_read_only_header({"X-MCP-Read-Only": "false"}))
        self.assertTrue(is_read_only_header({"X-MCP-Read-Only": "true"}))
        self.assertTrue(is_read_only_header({"x-mcp-read-only": " 1 "}))
        self.assertTrue(is_read_only_header({"x-mcp-read-only": "YES"}))

    def test_extract_request_id(self) -> None:
        self.assertEqual(extract_request_id({"X-Request-Id": " req-123 "}), "req-123")
        self.assertEqual(
            extract_request_id({"x-request-id": "   "}, generator=lambda: "gen-1"),
            "gen-1",
        )
        generated = extract_request_id({})
        self.assertTrue(len(generated) >= 16)

    def test_assert_not_in_kubernetes(self) -> None:
        assert_not_in_kubernetes(env={}, path_exists=lambda _p: False)

        with self.assertRaises(KubernetesEnvironmentError):
            assert_not_in_kubernetes(
                env={"KUBERNETES_SERVICE_HOST": "10.0.0.1"},
                path_exists=lambda _p: False,
            )
        with self.assertRaises(KubernetesEnvironmentError):
            assert_not_in_kubernetes(
                env={"KUBERNETES_PORT": "tcp://10.0.0.1:443"},
                path_exists=lambda _p: False,
            )
        with self.assertRaises(KubernetesEnvironmentError):
            assert_not_in_kubernetes(
                env={},
                path_exists=lambda _p: True,
            )


class TestAuditWriters(unittest.TestCase):
    def test_memory_audit_writer(self) -> None:
        writer = MemoryAuditWriter()
        rec = AuditRecord.create(
            request_id="req-1",
            command_id="ping",
            transport="cli",
            operation="read",
            read_only=False,
            success=True,
            duration_ms=1.23456,
            actor="ryan",
        )
        writer.write(rec)
        self.assertEqual(len(writer.records), 1)
        payload = writer.records[0].to_json()
        self.assertEqual(payload["requestId"], "req-1")
        self.assertEqual(payload["actor"], "ryan")
        self.assertEqual(payload["durationMs"], 1.235)
        self.assertNotIn("errorCode", payload)

        writer.clear()
        self.assertEqual(len(writer.records), 0)

    def test_jsonl_audit_writer_stream_and_file(self) -> None:
        stream = io.StringIO()
        stream_writer = JsonlAuditWriter(stream)
        err_rec = AuditRecord.create(
            request_id="req-2",
            command_id="delete_item",
            transport="mcp",
            operation="destructive",
            read_only=True,
            success=False,
            duration_ms=0.5,
            error_code="READ_ONLY_VIOLATION",
            error_message="blocked",
        )
        stream_writer.write(err_rec)
        parsed = json.loads(stream.getvalue().strip())
        self.assertEqual(parsed["errorCode"], "READ_ONLY_VIOLATION")
        self.assertEqual(parsed["errorMessage"], "blocked")

        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "nested" / "audit.jsonl"
            file_writer = JsonlAuditWriter(log_path)
            file_writer.write(err_rec)
            lines = log_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["commandId"], "delete_item")


class TestHealthRegistry(unittest.TestCase):
    def test_healthz_and_readyz_states(self) -> None:
        registry = HealthRegistry()
        registry.register_liveness("process", lambda: True)
        registry.register_readiness(
            "cache",
            lambda: ProbeResult(name="", status="degraded", detail="warming", latency_ms=2.5),
        )
        registry.register_readiness("db", lambda: True)

        live = registry.healthz()
        self.assertEqual(live.status, "ok")
        self.assertEqual(live.http_status, 200)
        self.assertEqual(live.to_json()["endpoint"], "/healthz")

        ready = registry.readyz()
        self.assertEqual(ready.status, "degraded")
        self.assertEqual(ready.http_status, 200)
        self.assertEqual(ready.checks[0].name, "cache")
        self.assertEqual(ready.to_json()["checks"][0]["detail"], "warming")  # type: ignore[index]

    def test_health_failures_and_exceptions(self) -> None:
        registry = HealthRegistry()
        registry.register_liveness("bool_fail", lambda: False)

        def exploding() -> bool:
            raise RuntimeError("socket closed")

        registry.register_readiness("boom", exploding)

        live = registry.healthz()
        self.assertEqual(live.status, "fail")
        self.assertEqual(live.http_status, 503)

        ready = registry.readyz()
        self.assertEqual(ready.status, "fail")
        self.assertEqual(ready.http_status, 503)
        self.assertIn("RuntimeError: socket closed", ready.checks[0].detail)

    def test_health_rejects_empty_names(self) -> None:
        registry = HealthRegistry()
        with self.assertRaises(ValueError):
            registry.register_liveness("  ", lambda: True)
        with self.assertRaises(ValueError):
            registry.register_readiness("", lambda: True)


class TestCompactionBudget(unittest.TestCase):
    def test_invalid_budget_raises(self) -> None:
        with self.assertRaises(ValueError):
            CompactionBudget(max_chars=0)
        with self.assertRaises(ValueError):
            CompactionBudget(max_items=0)

    def test_compact_text_and_items_and_json(self) -> None:
        budget = CompactionBudget(max_chars=40, max_items=2, truncation_marker="...[cut]")
        untrimmed = budget.compact_text("hello")
        self.assertFalse(untrimmed.truncated)
        self.assertEqual(untrimmed.text, "hello")

        trimmed = budget.compact_text("x" * 100)
        self.assertTrue(trimmed.truncated)
        self.assertEqual(trimmed.final_chars, 40)
        self.assertTrue(trimmed.text.endswith("...[cut]"))

        tiny = CompactionBudget(max_chars=4, max_items=2, truncation_marker="...[too-long-marker]")
        tiny_res = tiny.compact_text("abcdefgh")
        self.assertTrue(tiny_res.truncated)
        self.assertEqual(tiny_res.text, "abcd")

        kept, dropped = budget.compact_items([1, 2])
        self.assertEqual(kept, [1, 2])
        self.assertEqual(dropped, 0)

        json_res = budget.compact_json([1, 2, 3, 4])
        self.assertTrue(json_res.truncated)
        self.assertEqual(json_res.dropped_items, 2)


if __name__ == "__main__":
    unittest.main()
