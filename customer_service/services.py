# ruff: noqa: TID251 - the cancellation gates are asyncio coordination primitives for the
# asyncio-only contract harness and mirror the repository's asyncio cancellation tests.
"""Deterministic in-process customer-service backend.

No network or real payment system is involved: the same seeded data drives the 300-case
contract run, the pytest suite and the overhead/memory gates. Counters and an ordered event
log let the verification harness prove that retries do not re-run earlier steps and that
cancellation leaves no committed side effects.
"""

from __future__ import annotations

import asyncio
import itertools
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .schemas import (
    Customer,
    Escalation,
    Order,
    OrderStatus,
    RefundReason,
    RefundRecord,
    SupportTicket,
    TicketPriority,
)


class ServiceError(Exception):
    """A business-level service error.

    ``retryable`` errors are surfaced to the model as ``ModelRetry`` so it can correct the
    arguments (for example an unknown order id). Non-retryable errors fail the turn.
    """

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass
class ServiceEvent:
    """One ordered start/end event used to prove tool execution ordering."""

    sequence: int
    kind: str
    tool: str
    detail: str
    at_ns: int


@dataclass
class CustomerServiceBackend:
    """In-memory order/customer/refund/ticket store with instrumentation."""

    customers: dict[str, Customer] = field(default_factory=dict)
    orders: dict[str, Order] = field(default_factory=dict)
    refunds: dict[str, RefundRecord] = field(default_factory=dict)
    tickets: dict[str, SupportTicket] = field(default_factory=dict)
    escalations: list[Escalation] = field(default_factory=list)
    tool_calls: Counter[str] = field(default_factory=Counter)
    events: list[ServiceEvent] = field(default_factory=list)
    refund_gate: asyncio.Event | None = None
    refund_started: asyncio.Event = field(default_factory=asyncio.Event)
    refund_commits: int = 0
    _ids: itertools.count[int] = field(default_factory=itertools.count, repr=False)
    _event_seq: itertools.count[int] = field(default_factory=itertools.count, repr=False)

    @classmethod
    def seeded(cls) -> CustomerServiceBackend:
        backend = cls()
        backend.customers = {
            'C-1001': Customer(
                customer_id='C-1001',
                name='王小明',
                vip=True,
                preferred_refund_channel='original_payment',
            ),
            'C-2002': Customer(customer_id='C-2002', name='李华'),
            'C-3003': Customer(customer_id='C-3003', name='赵静', preferred_refund_channel='balance'),
        }
        backend.orders = {
            'O-1001': Order(
                order_id='O-1001',
                customer_id='C-1001',
                status=OrderStatus.DELIVERED,
                paid_amount=200.0,
                refundable_amount=200.0,
                refundable=True,
                items=['无线耳机 ×1'],
            ),
            'O-1002': Order(
                order_id='O-1002',
                customer_id='C-1001',
                status=OrderStatus.SHIPPED,
                paid_amount=159.0,
                refundable_amount=159.0,
                refundable=True,
                items=['手机壳 ×2'],
            ),
            'O-2001': Order(
                order_id='O-2001',
                customer_id='C-2002',
                status=OrderStatus.COMPLETED,
                paid_amount=88.5,
                refundable_amount=88.5,
                refundable=True,
                items=['保温杯 ×1'],
            ),
            'O-2002': Order(
                order_id='O-2002',
                customer_id='C-2002',
                status=OrderStatus.CANCELLED,
                paid_amount=1299.0,
                refundable_amount=0.0,
                refundable=False,
                items=['显示器 ×1'],
            ),
            'O-3001': Order(
                order_id='O-3001',
                customer_id='C-3003',
                status=OrderStatus.DELIVERED,
                paid_amount=49.9,
                refundable_amount=49.9,
                refundable=True,
                items=['数据线 ×3'],
            ),
        }
        return backend

    def _log(self, kind: str, tool: str, detail: str) -> None:
        self.events.append(
            ServiceEvent(
                sequence=next(self._event_seq),
                kind=kind,
                tool=tool,
                detail=detail,
                at_ns=time.perf_counter_ns(),
            )
        )

    def event_order(self, tool: str) -> list[ServiceEvent]:
        return [event for event in self.events if event.tool == tool]

    async def get_customer(self, customer_id: str) -> Customer:
        self.tool_calls['get_customer'] += 1
        self._log('start', 'get_customer', customer_id)
        customer = self.customers.get(customer_id)
        if customer is None:
            raise ServiceError(f'未找到客户 {customer_id}，请核对客户编号（例如 C-1001）。')
        self._log('end', 'get_customer', customer_id)
        return customer

    async def list_customer_orders(self, customer_id: str) -> list[Order]:
        self.tool_calls['list_customer_orders'] += 1
        self._log('start', 'list_customer_orders', customer_id)
        if customer_id not in self.customers:
            raise ServiceError(f'未找到客户 {customer_id}，请核对客户编号（例如 C-1001）。')
        orders = [order for order in self.orders.values() if order.customer_id == customer_id]
        self._log('end', 'list_customer_orders', f'{len(orders)} orders')
        return orders

    async def get_order(self, order_id: str) -> Order:
        self.tool_calls['get_order'] += 1
        self._log('start', 'get_order', order_id)
        order = self.orders.get(order_id)
        if order is None:
            raise ServiceError(f'未找到订单 {order_id}，请核对订单号（格式如 O-1001）。')
        self._log('end', 'get_order', order_id)
        return order

    async def create_refund(
        self,
        order_id: str,
        amount: float,
        reason: RefundReason,
        *,
        chain_snapshot: dict[str, Any] | None = None,
    ) -> RefundRecord:
        self.tool_calls['request_refund'] += 1
        self._log('start', 'request_refund', f'{order_id}:{amount}')
        if self.refund_gate is not None:
            self.refund_started.set()
            await self.refund_gate.wait()

        order = self.orders.get(order_id)
        if order is None:
            raise ServiceError(f'未找到订单 {order_id}，无法退款。')
        if not order.refundable or order.refundable_amount <= 0:
            raise ServiceError(
                f'订单 {order_id} 当前状态为 {order.status.value}，不支持退款。',
                retryable=False,
            )
        if amount > order.refundable_amount + 1e-9:
            raise ServiceError(
                f'退款金额 {amount:.2f} 超过订单可退金额 {order.refundable_amount:.2f}，请按订单金额修正。'
            )

        refund_id = f'R-{next(self._ids) + 1000}'
        chain_verified = bool(
            chain_snapshot
            and chain_snapshot.get('order_id') == order_id
            and abs(float(chain_snapshot.get('refundable_amount', -1)) - order.refundable_amount) < 1e-9
        )
        record = RefundRecord(
            refund_id=refund_id,
            order_id=order_id,
            customer_id=order.customer_id,
            amount=round(amount, 2),
            reason=reason,
            status='requested',
            chain_verified=chain_verified,
        )
        self.refunds[refund_id] = record
        self.refund_commits += 1
        self._log('end', 'request_refund', f'{refund_id}:{record.status}')
        return record

    async def create_ticket(
        self,
        customer_id: str,
        subject: str,
        priority: TicketPriority = TicketPriority.NORMAL,
    ) -> SupportTicket:
        self.tool_calls['create_ticket'] += 1
        self._log('start', 'create_ticket', subject)
        ticket_id = f'T-{next(self._ids) + 5000}'
        ticket = SupportTicket(ticket_id=ticket_id, customer_id=customer_id, subject=subject, priority=priority)
        self.tickets[ticket_id] = ticket
        self._log('end', 'create_ticket', ticket_id)
        return ticket

    async def escalate(
        self, *, tool_name: str, reason: str, attempt_count: int, customer_id: str | None = None
    ) -> Escalation:
        escalation = Escalation(
            escalation_id=f'E-{next(self._ids) + 9000}',
            customer_id=customer_id,
            tool_name=tool_name,
            reason=reason[:500],
            attempt_count=attempt_count,
        )
        self.escalations.append(escalation)
        return escalation
