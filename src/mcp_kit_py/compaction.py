"""Deterministic output compaction budget to protect agent context windows."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Sequence, TypeVar

from .types import JsonValue

TItem = TypeVar("TItem")


@dataclass(frozen=True)
class CompactionResult:
    """Outcome of compacting text or JSON output under a CompactionBudget."""

    text: str
    original_chars: int
    final_chars: int
    truncated: bool
    dropped_items: int = 0


@dataclass(frozen=True)
class CompactionBudget:
    """Bounds output character length and list item counts deterministically."""

    max_chars: int = 16_000
    max_items: int = 200
    truncation_marker: str = "\n... [truncated by CompactionBudget]"

    def __post_init__(self) -> None:
        if self.max_chars <= 0:
            raise ValueError("max_chars must be positive")
        if self.max_items <= 0:
            raise ValueError("max_items must be positive")

    def compact_text(self, text: str) -> CompactionResult:
        original_len = len(text)
        if original_len <= self.max_chars:
            return CompactionResult(
                text=text,
                original_chars=original_len,
                final_chars=original_len,
                truncated=False,
            )

        marker = self.truncation_marker
        if len(marker) >= self.max_chars:
            sliced = text[: self.max_chars]
            return CompactionResult(
                text=sliced,
                original_chars=original_len,
                final_chars=len(sliced),
                truncated=True,
            )

        keep = self.max_chars - len(marker)
        compacted = text[:keep] + marker
        return CompactionResult(
            text=compacted,
            original_chars=original_len,
            final_chars=len(compacted),
            truncated=True,
        )

    def compact_items(self, items: Sequence[TItem]) -> tuple[list[TItem], int]:
        if len(items) <= self.max_items:
            return list(items), 0
        kept = list(items[: self.max_items])
        dropped = len(items) - len(kept)
        return kept, dropped

    def compact_json(self, value: JsonValue) -> CompactionResult:
        dropped_items = 0
        bounded_value: JsonValue = value
        if isinstance(value, list) and len(value) > self.max_items:
            kept, dropped_items = self.compact_items(value)
            bounded_value = kept

        rendered = json.dumps(bounded_value, indent=2, sort_keys=True)
        text_result = self.compact_text(rendered)
        return CompactionResult(
            text=text_result.text,
            original_chars=text_result.original_chars,
            final_chars=text_result.final_chars,
            truncated=text_result.truncated or dropped_items > 0,
            dropped_items=dropped_items,
        )
