"""Per-run dependency container shared by the assistant and its tools."""

from __future__ import annotations

import dataclasses

from pydantic_ai.messages import ModelMessage

from .chain import ChainLedger
from .memory import ConversationMemory
from .services import CustomerServiceBackend


@dataclasses.dataclass
class CustomerDeps:
    """Everything the customer-service tools need for one ``agent.run`` call."""

    backend: CustomerServiceBackend
    memory: ConversationMemory
    chain: ChainLedger


@dataclasses.dataclass
class CustomerSession:
    """One customer conversation: bounded history, memory and the chain ledger."""

    session_id: str
    backend: CustomerServiceBackend = dataclasses.field(default_factory=CustomerServiceBackend.seeded)
    memory: ConversationMemory = dataclasses.field(default_factory=ConversationMemory)
    chain: ChainLedger = dataclasses.field(default_factory=ChainLedger)
    history: list[ModelMessage] = dataclasses.field(default_factory=list)
    turns: int = 0
