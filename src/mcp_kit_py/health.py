"""Liveness (/healthz) and readiness (/readyz) health probe registry."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Literal, TypeAlias

from .types import JsonObject, JsonValue

HealthStatus: TypeAlias = Literal["ok", "degraded", "fail"]
HealthCheckFn: TypeAlias = Callable[[], "ProbeResult | bool"]


@dataclass(frozen=True)
class ProbeResult:
    """Result of evaluating a single named health check."""

    name: str
    status: HealthStatus
    detail: str = ""
    latency_ms: float = 0.0

    def to_json(self) -> JsonObject:
        payload: JsonObject = {
            "name": self.name,
            "status": self.status,
            "latencyMs": round(self.latency_ms, 3),
        }
        if self.detail:
            payload["detail"] = self.detail
        return payload


@dataclass(frozen=True)
class HealthReport:
    """Aggregated report for /healthz or /readyz."""

    endpoint: Literal["/healthz", "/readyz"]
    status: HealthStatus
    http_status: int
    checks: tuple[ProbeResult, ...]

    def to_json(self) -> JsonObject:
        checks_json: list[JsonValue] = [check.to_json() for check in self.checks]
        return {
            "endpoint": self.endpoint,
            "status": self.status,
            "httpStatus": self.http_status,
            "checks": checks_json,
        }


class HealthRegistry:
    """Registry for liveness (/healthz) and readiness (/readyz) probes."""

    def __init__(self) -> None:
        self._liveness: dict[str, HealthCheckFn] = {}
        self._readiness: dict[str, HealthCheckFn] = {}

    def register_liveness(self, name: str, check: HealthCheckFn) -> None:
        if not name.strip():
            raise ValueError("Health check name must be non-empty")
        self._liveness[name] = check

    def register_readiness(self, name: str, check: HealthCheckFn) -> None:
        if not name.strip():
            raise ValueError("Health check name must be non-empty")
        self._readiness[name] = check

    def _run_suite(
        self,
        endpoint: Literal["/healthz", "/readyz"],
        checks: dict[str, HealthCheckFn],
    ) -> HealthReport:
        results: list[ProbeResult] = []
        overall: HealthStatus = "ok"

        for name, check in checks.items():
            started = time.perf_counter()
            try:
                outcome = check()
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                if isinstance(outcome, ProbeResult):
                    probe = ProbeResult(
                        name=outcome.name or name,
                        status=outcome.status,
                        detail=outcome.detail,
                        latency_ms=outcome.latency_ms if outcome.latency_ms > 0 else elapsed_ms,
                    )
                else:
                    probe = ProbeResult(
                        name=name,
                        status="ok" if outcome else "fail",
                        detail="" if outcome else "check returned false",
                        latency_ms=elapsed_ms,
                    )
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                probe = ProbeResult(
                    name=name,
                    status="fail",
                    detail=f"{type(exc).__name__}: {exc}",
                    latency_ms=elapsed_ms,
                )

            results.append(probe)
            if probe.status == "fail":
                overall = "fail"
            elif probe.status == "degraded" and overall == "ok":
                overall = "degraded"

        http_status = 503 if overall == "fail" else 200
        return HealthReport(
            endpoint=endpoint,
            status=overall,
            http_status=http_status,
            checks=tuple(results),
        )

    def healthz(self) -> HealthReport:
        """Evaluate all registered liveness probes."""
        return self._run_suite("/healthz", self._liveness)

    def readyz(self) -> HealthReport:
        """Evaluate all registered readiness probes."""
        return self._run_suite("/readyz", self._readiness)
