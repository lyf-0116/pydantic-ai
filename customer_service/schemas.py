"""Strict declarations for the customer-service assistant.

The tool argument constraints and the structured output model are the contract the
verification harness checks. They are intentionally strict (enums, patterns, ranges and
``extra='forbid'``): a malformed tool call must fail validation and be retried at the
tool step instead of being silently accepted by loosening the schema.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class OrderStatus(StrEnum):
    """Lifecycle status of a customer order."""

    PENDING_PAYMENT = 'pending_payment'
    PAID = 'paid'
    SHIPPED = 'shipped'
    DELIVERED = 'delivered'
    COMPLETED = 'completed'
    CANCELLED = 'cancelled'


class RefundReason(StrEnum):
    """Allowed reasons for a refund request."""

    DAMAGED = 'damaged'
    WRONG_ITEM = 'wrong_item'
    NOT_AS_DESCRIBED = 'not_as_described'
    LATE_DELIVERY = 'late_delivery'
    NO_LONGER_NEEDED = 'no_longer_needed'


class TicketPriority(StrEnum):
    """Support ticket priority."""

    LOW = 'low'
    NORMAL = 'normal'
    HIGH = 'high'
    URGENT = 'urgent'


class StrictModel(BaseModel):
    """Base model that rejects undeclared fields."""

    model_config = ConfigDict(extra='forbid')


class Customer(StrictModel):
    """A customer record."""

    customer_id: str = Field(min_length=3, description='Customer identifier, e.g. C-1001.')
    name: str = Field(min_length=1)
    vip: bool = False
    preferred_refund_channel: Literal['original_payment', 'bank_card', 'balance'] = 'original_payment'


class Order(StrictModel):
    """An order with the facts a refund decision needs."""

    order_id: str = Field(min_length=4, pattern=r'^O-\d{4,}$')
    customer_id: str = Field(min_length=3)
    status: OrderStatus
    paid_amount: float = Field(gt=0)
    refundable_amount: float = Field(ge=0)
    refundable: bool
    items: list[str] = Field(default_factory=list)


class RefundRecord(StrictModel):
    """The result of a successful refund."""

    refund_id: str
    order_id: str
    customer_id: str
    amount: float = Field(gt=0)
    reason: RefundReason
    status: Literal['requested', 'approved', 'rejected'] = 'requested'
    chain_verified: bool = False


class SupportTicket(StrictModel):
    """A support ticket created for a customer."""

    ticket_id: str
    customer_id: str
    subject: str = Field(min_length=2, max_length=120)
    priority: TicketPriority = TicketPriority.NORMAL


class Escalation(StrictModel):
    """A manual-review escalation created when automated retries are exhausted."""

    escalation_id: str
    customer_id: str | None = None
    tool_name: str
    reason: str = Field(min_length=1)
    attempt_count: int = Field(ge=0)


class ActionRecord(StrictModel):
    """One tool action the assistant took while answering."""

    tool: str = Field(min_length=1)
    ok: bool
    summary: str = Field(min_length=1)


class AssistantAnswer(StrictModel):
    """The strict structured output of one customer-service turn.

    ``conclusion`` is the customer-facing answer and must always be a non-empty, explicit
    statement. The runtime wrapper additionally guarantees a non-empty conclusion even when
    the run fails after exhausting retries.
    """

    conclusion: str = Field(min_length=1, max_length=4000)
    status: Literal['resolved', 'action_taken', 'needs_manual_review', 'failed']
    actions: list[ActionRecord] = Field(default_factory=list)
    order_id: str | None = None
    refund_id: str | None = None
    ticket_id: str | None = None
