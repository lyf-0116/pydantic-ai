"""The customer-service tool declarations.

Every parameter carries a strict Pydantic constraint (pattern, range or enum). Invalid
arguments fail validation inside the tool step and become retry feedback for the model; the
schemas are never relaxed to make a failing call pass.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from pydantic_ai import ModelRetry, RunContext

from .deps import CustomerDeps
from .schemas import Order, RefundReason, RefundRecord, SupportTicket, TicketPriority
from .services import ServiceError

OrderId = Annotated[
    str,
    Field(min_length=4, pattern=r'^O-\d{4,}$', description='订单号，格式为 O- 加至少四位数字，例如 O-1001。'),
]
CustomerId = Annotated[
    str,
    Field(min_length=3, description='客户编号，例如 C-1001。'),
]
Amount = Annotated[
    float,
    Field(gt=0, le=100000, description='退款金额（元），必须大于 0 且不超过 100000。'),
]
Subject = Annotated[str, Field(min_length=2, max_length=120, description='工单标题，2 到 120 字。')]


async def get_customer(ctx: RunContext[CustomerDeps], customer_id: CustomerId) -> object:
    """Look up a customer profile, including name, VIP status and preferred refund channel."""
    try:
        return await ctx.deps.backend.get_customer(customer_id)
    except ServiceError as error:
        raise ModelRetry(str(error)) from error


async def get_order(ctx: RunContext[CustomerDeps], order_id: OrderId) -> Order:
    """Look up an order by id: status, paid amount and refundable amount.

    Call this before requesting a refund so the refund amount is checked against the order.
    """
    try:
        order = await ctx.deps.backend.get_order(order_id)
    except ServiceError as error:
        raise ModelRetry(str(error)) from error
    ctx.deps.chain.publish(f'order:{order.order_id}', 'get_order', order.model_dump(mode='json'))
    return order


async def list_customer_orders(ctx: RunContext[CustomerDeps], customer_id: CustomerId) -> list[Order]:
    """List every order belonging to a customer."""
    try:
        return await ctx.deps.backend.list_customer_orders(customer_id)
    except ServiceError as error:
        raise ModelRetry(str(error)) from error


async def request_refund(
    ctx: RunContext[CustomerDeps],
    order_id: OrderId,
    amount: Amount,
    reason: RefundReason,
) -> RefundRecord:
    """Request a refund for a verified order.

    The amount must not exceed the order's refundable amount and ``reason`` must be one of
    the allowed refund reasons. When ``get_order`` ran earlier in the same turn, the run-scoped
    chain ledger supplies its snapshot so this tool verifies against the first tool's real
    result instead of executing independently.
    """
    snapshot = ctx.deps.chain.get(f'order:{order_id}')
    try:
        record = await ctx.deps.backend.create_refund(order_id, amount, reason, chain_snapshot=snapshot)
    except ServiceError as error:
        raise ModelRetry(str(error)) from error
    ctx.deps.chain.publish(f'refund:{order_id}', 'request_refund', record.model_dump(mode='json'))
    return record


async def create_ticket(
    ctx: RunContext[CustomerDeps],
    customer_id: CustomerId,
    subject: Subject,
    priority: TicketPriority = TicketPriority.NORMAL,
) -> SupportTicket:
    """Create a manual-support ticket for escalation when automation cannot finish."""
    try:
        return await ctx.deps.backend.create_ticket(customer_id, subject, priority)
    except ServiceError as error:
        raise ModelRetry(str(error)) from error
