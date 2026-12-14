"""Unit tests for CommandSpec, validators, CommandRegistry, and parity checks."""

from __future__ import annotations

import unittest
from dataclasses import dataclass

from mcp_kit_py import (
    CommandNotFoundError,
    CommandRegistry,
    CommandSpec,
    MemoryAuditWriter,
    NoOpValidator,
    ObjectValidator,
    ParityViolationError,
    PydanticValidator,
    ReadOnlyViolationError,
    RegistrationError,
    ToolAnnotations,
    ValidationError,
)
from mcp_kit_py.types import JsonObject, JsonValue


@dataclass(frozen=True)
class Ctx:
    tenant: str


@dataclass(frozen=True)
class EchoIn:
    message: str


@dataclass(frozen=True)
class EchoOut:
    tenant: str
    echoed: str


class _FakePydanticModel:
    def __init__(self, name: str) -> None:
        self.name = name

    @classmethod
    def model_validate(cls, obj: JsonObject) -> _FakePydanticModel:
        val = obj.get("name")
        if not isinstance(val, str) or not val:
            raise ValueError("name is required")
        return cls(name=val)


class _CustomSerializer:
    def serialize(self, output: EchoOut) -> JsonValue:
        return {"custom": f"{output.tenant}:{output.echoed}"}


def _parse_echo(raw: JsonObject) -> EchoIn:
    msg = raw.get("message")
    if not isinstance(msg, str) or not msg:
        raise ValueError("message must be a non-empty string")
    return EchoIn(message=msg)


class TestCommandRegistry(unittest.TestCase):
    def _build_registry(self) -> CommandRegistry[Ctx]:
        registry: CommandRegistry[Ctx] = CommandRegistry(tool_prefix="acme")
        registry.register(
            CommandSpec(
                id="echo",
                mcp_name="acme_echo",
                cli_path=("echo",),
                description="Echo a message.",
                read_only_description="Echo a message (read-only).",
                operation="read",
                input_schema={"type": "object", "properties": {"message": {"type": "string"}}},
                validator=ObjectValidator(_parse_echo),
                handler=lambda inp, ctx: EchoOut(tenant=ctx.tenant, echoed=inp.message),
            )
        )
        registry.register(
            CommandSpec(
                id="create_item",
                mcp_name="acme_create_item",
                cli_path=("items", "create"),
                description="[WRITE] Create a new item.",
                operation="write",
                input_schema={"type": "object", "properties": {"name": {"type": "string"}}},
                validator=PydanticValidator(_FakePydanticModel),
                handler=lambda inp, ctx: {"created": inp.name, "tenant": ctx.tenant},
            )
        )
        registry.register(
            CommandSpec(
                id="delete_item",
                mcp_name="acme_delete_item",
                cli_path=("items", "delete"),
                description="[WRITE] Permanently delete an item.",
                operation="destructive",
                input_schema={"type": "object"},
                validator=NoOpValidator(),
                handler=lambda inp, ctx: {"deleted": inp.get("id"), "tenant": ctx.tenant},
            )
        )
        return registry

    def test_prefix_normalization_and_validation(self) -> None:
        self.assertEqual(CommandRegistry[Ctx]("acme").tool_prefix, "acme_")
        self.assertEqual(CommandRegistry[Ctx]("acme_").tool_prefix, "acme_")
        with self.assertRaises(RegistrationError):
            CommandRegistry[Ctx]("   ")

    def test_registration_invariants(self) -> None:
        registry = self._build_registry()
        report = registry.verify_parity(strict=True)
        self.assertTrue(report.ok)
        self.assertEqual(report.command_count, 3)

        # Missing prefix
        with self.assertRaises(RegistrationError):
            registry.register(
                CommandSpec(
                    id="bad_prefix",
                    mcp_name="other_ping",
                    cli_path=("other",),
                    description="Ping.",
                    operation="read",
                    input_schema={"type": "object"},
                    validator=NoOpValidator(),
                    handler=lambda inp, ctx: inp,
                )
            )

        # Mutating without [WRITE]
        with self.assertRaises(RegistrationError):
            registry.register(
                CommandSpec(
                    id="bad_write",
                    mcp_name="acme_bad_write",
                    cli_path=("bad", "write"),
                    description="Missing write prefix.",
                    operation="write",
                    input_schema={"type": "object"},
                    validator=NoOpValidator(),
                    handler=lambda inp, ctx: inp,
                )
            )

        # Read with [WRITE]
        with self.assertRaises(RegistrationError):
            registry.register(
                CommandSpec(
                    id="bad_read",
                    mcp_name="acme_bad_read",
                    cli_path=("bad", "read"),
                    description="[WRITE] Should not be on read.",
                    operation="read",
                    input_schema={"type": "object"},
                    validator=NoOpValidator(),
                    handler=lambda inp, ctx: inp,
                )
            )

        # Empty id / empty cli_path / duplicates
        with self.assertRaises(RegistrationError):
            registry.register(
                CommandSpec(
                    id=" ",
                    mcp_name="acme_blank",
                    cli_path=("blank",),
                    description="Blank.",
                    operation="read",
                    input_schema={"type": "object"},
                    validator=NoOpValidator(),
                    handler=lambda inp, ctx: inp,
                )
            )
        with self.assertRaises(RegistrationError):
            registry.register(
                CommandSpec(
                    id="empty_path",
                    mcp_name="acme_empty_path",
                    cli_path=(),
                    description="Empty.",
                    operation="read",
                    input_schema={"type": "object"},
                    validator=NoOpValidator(),
                    handler=lambda inp, ctx: inp,
                )
            )
        with self.assertRaises(RegistrationError):
            registry.register(
                CommandSpec(
                    id="echo",
                    mcp_name="acme_echo2",
                    cli_path=("echo2",),
                    description="Dup id.",
                    operation="read",
                    input_schema={"type": "object"},
                    validator=NoOpValidator(),
                    handler=lambda inp, ctx: inp,
                )
            )
        with self.assertRaises(RegistrationError):
            registry.register(
                CommandSpec(
                    id="echo2",
                    mcp_name="acme_echo",
                    cli_path=("echo2",),
                    description="Dup mcp.",
                    operation="read",
                    input_schema={"type": "object"},
                    validator=NoOpValidator(),
                    handler=lambda inp, ctx: inp,
                )
            )
        with self.assertRaises(RegistrationError):
            registry.register(
                CommandSpec(
                    id="echo2",
                    mcp_name="acme_echo2",
                    cli_path=("echo",),
                    description="Dup cli.",
                    operation="read",
                    input_schema={"type": "object"},
                    validator=NoOpValidator(),
                    handler=lambda inp, ctx: inp,
                )
            )

    def test_lookup_list_annotations_and_serializer(self) -> None:
        registry = self._build_registry()
        echo = registry.get_by_id("echo")
        self.assertEqual(echo.effective_description(read_only=False), "Echo a message.")
        self.assertEqual(echo.effective_description(read_only=True), "Echo a message (read-only).")
        self.assertTrue(echo.annotations.read_only_hint)
        self.assertFalse(echo.annotations.destructive_hint)

        delete_cmd = registry.get_by_mcp_name("acme_delete_item")
        self.assertTrue(delete_cmd.annotations.destructive_hint)
        self.assertFalse(delete_cmd.annotations.read_only_hint)

        self.assertEqual(len(registry.list_commands(read_only=False)), 3)
        self.assertEqual(len(registry.list_commands(read_only=True)), 1)

        with self.assertRaises(CommandNotFoundError):
            registry.get_by_id("missing")
        with self.assertRaises(CommandNotFoundError):
            registry.get_by_mcp_name("acme_missing")
        with self.assertRaises(CommandNotFoundError):
            registry.get_by_cli_path(("missing",))

        custom_reg: CommandRegistry[Ctx] = CommandRegistry("acme")
        spec = CommandSpec(
            id="custom",
            mcp_name="acme_custom",
            cli_path=("custom",),
            description="Custom serializer & annotations.",
            operation="read",
            input_schema={"type": "object"},
            validator=ObjectValidator(_parse_echo),
            handler=lambda inp, ctx: EchoOut(tenant=ctx.tenant, echoed=inp.message),
            serializer=_CustomSerializer(),
            annotations=ToolAnnotations(
                read_only_hint=True,
                destructive_hint=False,
                idempotent_hint=True,
                open_world_hint=True,
            ),
        )
        self.assertEqual(spec.effective_description(read_only=True), "Custom serializer & annotations.")
        bound = custom_reg.register(spec)
        self.assertTrue(bound.annotations.open_world_hint)
        res = custom_reg.execute(bound, {"message": "hi"}, Ctx(tenant="t1"), transport="cli")
        self.assertEqual(res.output, {"custom": "t1:hi"})

    def test_execute_validators_read_only_and_audit(self) -> None:
        registry = self._build_registry()
        audit = MemoryAuditWriter()
        ctx = Ctx(tenant="helms")

        echo = registry.get_by_id("echo")
        res = registry.execute(
            echo,
            {"message": "hello"},
            ctx,
            transport="mcp",
            request_id="req-99",
            audit_writer=audit,
            actor="agent",
        )
        self.assertEqual(res.output, {"tenant": "helms", "echoed": "hello"})
        self.assertEqual(audit.records[-1].success, True)

        # Validation failure via ObjectValidator
        with self.assertRaises(ValidationError):
            registry.execute(echo, {"message": ""}, ctx, transport="cli", audit_writer=audit)
        self.assertEqual(audit.records[-1].error_code, "VALIDATION_ERROR")

        # Validation failure via PydanticValidator
        create_cmd = registry.get_by_id("create_item")
        with self.assertRaises(ValidationError):
            registry.execute(create_cmd, {}, ctx, transport="cli", audit_writer=audit)
        self.assertEqual(audit.records[-1].error_code, "VALIDATION_ERROR")

        # Success via PydanticValidator
        created = registry.execute(create_cmd, {"name": "widget"}, ctx, transport="cli")
        self.assertEqual(created.output, {"created": "widget", "tenant": "helms"})

        # Read-only violation
        with self.assertRaises(ReadOnlyViolationError):
            registry.execute(
                create_cmd,
                {"name": "widget"},
                ctx,
                transport="mcp",
                read_only=True,
                audit_writer=audit,
            )
        self.assertEqual(audit.records[-1].error_code, "READ_ONLY_VIOLATION")

    def test_verify_parity_detects_corruption(self) -> None:
        registry = self._build_registry()
        registry._by_mcp_name.clear()  # noqa: SLF001 - intentionally simulate internal drift
        report = registry.verify_parity(strict=False)
        self.assertFalse(report.ok)
        self.assertTrue(len(report.issues) >= 1)
        with self.assertRaises(ParityViolationError):
            registry.verify_parity(strict=True)


if __name__ == "__main__":
    unittest.main()
