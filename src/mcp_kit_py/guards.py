"""Runtime safety guards and canonical HTTP/MCP headers."""

from __future__ import annotations

import os
import uuid
from typing import Callable, Mapping

from .types import KubernetesEnvironmentError

READ_ONLY_HEADER: str = "x-mcp-read-only"
REQUEST_ID_HEADER: str = "x-request-id"

_K8S_SERVICEACCOUNT_TOKEN_PATH: str = "/var/run/secrets/kubernetes.io/serviceaccount/token"
_TRUTHY_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})


def _get_header_case_insensitive(headers: Mapping[str, str], name: str) -> str | None:
    target = name.lower()
    for key, value in headers.items():
        if key.lower() == target:
            return value
    return None


def is_read_only_header(headers: Mapping[str, str]) -> bool:
    """Return True when the canonical x-mcp-read-only header requests read-only mode."""
    raw = _get_header_case_insensitive(headers, READ_ONLY_HEADER)
    if raw is None:
        return False
    return raw.strip().lower() in _TRUTHY_VALUES


def extract_request_id(
    headers: Mapping[str, str],
    *,
    generator: Callable[[], str] | None = None,
) -> str:
    """Extract x-request-id from headers or generate a deterministic/UUID fallback."""
    raw = _get_header_case_insensitive(headers, REQUEST_ID_HEADER)
    if raw is not None:
        stripped = raw.strip()
        if stripped:
            return stripped
    if generator is not None:
        return generator()
    return str(uuid.uuid4())


def assert_not_in_kubernetes(
    env: Mapping[str, str] | None = None,
    *,
    path_exists: Callable[[str], bool] | None = None,
) -> None:
    """Guard against accidentally running a local-only MCP server inside a Kubernetes pod.

    Checks standard Kubernetes pod environment variables and the mounted service
    account token path. Raises ``KubernetesEnvironmentError`` if detected.
    """
    environ: Mapping[str, str] = os.environ if env is None else env
    exists_fn: Callable[[str], bool] = os.path.exists if path_exists is None else path_exists

    if environ.get("KUBERNETES_SERVICE_HOST"):
        raise KubernetesEnvironmentError("KUBERNETES_SERVICE_HOST is set")
    if environ.get("KUBERNETES_PORT"):
        raise KubernetesEnvironmentError("KUBERNETES_PORT is set")
    if exists_fn(_K8S_SERVICEACCOUNT_TOKEN_PATH):
        raise KubernetesEnvironmentError(
            f"Kubernetes service account token found at {_K8S_SERVICEACCOUNT_TOKEN_PATH}"
        )
