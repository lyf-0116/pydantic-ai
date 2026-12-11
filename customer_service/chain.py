"""Run-scoped handoff ledger for dependent tools in one assistant turn.

The agent loop already passes every tool result back to the model on the next step, which is
the primary way two tools chain. When one model response emits two *co-emitted* calls whose
second step needs the first result, the downstream tool is declared ``sequential=True`` so the
framework runs the prior segment to completion first; this ledger is the explicit, typed
channel through which the earlier tool's structured result reaches the later one.
"""

from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass(frozen=True)
class ChainHandoff:
    """One published result visible to later tools in the same turn."""

    key: str
    tool: str
    payload: dict[str, Any]
    sequence: int


@dataclasses.dataclass
class ChainLedger:
    """Per-session, per-run tool-result store.

    A session owns one ledger; every ``agent.run`` call shares it through ``RunContext.deps``.
    Keys are namespaced by domain identifier (``order:O-1001``) so repeated turns do not
    collide.
    """

    _snapshots: dict[str, dict[str, Any]] = dataclasses.field(default_factory=dict)
    trace: list[ChainHandoff] = dataclasses.field(default_factory=list)
    _sequence: int = 0

    def publish(self, key: str, tool: str, payload: dict[str, Any]) -> None:
        """Store ``payload`` under ``key`` and record the handoff for verification."""
        self._sequence += 1
        snapshot = dict(payload)
        self._snapshots[key] = snapshot
        self.trace.append(ChainHandoff(key=key, tool=tool, payload=snapshot, sequence=self._sequence))

    def get(self, key: str) -> dict[str, Any] | None:
        """Return the most recent snapshot for ``key``, or ``None``."""
        return self._snapshots.get(key)

    def tools_in_order(self) -> list[str]:
        """Return the names of publishing tools in publish order."""
        return [handoff.tool for handoff in self.trace]
