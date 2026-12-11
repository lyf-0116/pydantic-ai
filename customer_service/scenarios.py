# ruff: noqa: TID251 - this is the asyncio-specific 300-Q&A contract harness; it exercises
# raw asyncio task cancellation, matching the repository's tests under ``tests/``.
"""Deterministic 300-Q&A contract harness for the customer-service assistant.

Every case drives the real :class:`CustomerServiceAssistant` through Pydantic AI's graph with
a scripted ``FunctionModel`` (no network, no API key). The 300 cases are distributed across
the production failure modes from the task:

- happy multi-step and co-emitted tool chains (results must flow between tools);
- malformed tool arguments that recover inside the retry budget (only that step retries);
- retry-budget exhaustion (an explicit conclusion, never an empty string);
- cancellation during the model request, inside a tool, and via a timeout watchdog
  (no further calls or committed side effects);
- long-memory recall through the bounded memory instructions.

Each case records concrete violations; the suite is green only when all 300 pass.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from pydantic_ai import CancellationToken
from pydantic_ai.exceptions import RunCancelled
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from .assistant import CustomerServiceAssistant
from .deps import CustomerSession
from .schemas import ActionRecord, AssistantAnswer, RefundReason
from .services import CustomerServiceBackend

SCRIPT_SEED = 20261211

HAPPY_MULTI = 'happy_multi'
HAPPY_BATCH = 'happy_batch'
RECOVER = 'recover_bad_args'
EXHAUST_TOOL = 'exhaust_tool_retries'
EXHAUST_OUTPUT = 'exhaust_output_retries'
CANCEL_MODEL = 'cancel_during_model'
CANCEL_TOOL = 'cancel_during_tool'
CANCEL_TIMEOUT = 'cancel_timeout_watchdog'
MEMORY_RECALL = 'long_memory_recall'

CATEGORY_COUNTS = {
    HAPPY_MULTI: 100,
    HAPPY_BATCH: 30,
    RECOVER: 90,
    EXHAUST_TOOL: 24,
    EXHAUST_OUTPUT: 6,
    CANCEL_MODEL: 12,
    CANCEL_TOOL: 12,
    CANCEL_TIMEOUT: 6,
    MEMORY_RECALL: 20,
}

ORDER_POOL: tuple[tuple[str, str, float, bool], ...] = (
    ('O-1001', 'C-1001', 200.0, True),
    ('O-1002', 'C-1001', 159.0, True),
    ('O-2001', 'C-2002', 88.5, True),
    ('O-3001', 'C-3003', 49.9, True),
)

MEMORIES: tuple[tuple[str, str, str, str], ...] = (
    ('C-1001', 'CS-7788', 'original_payment', '原路退回原支付账户'),
    ('C-2002', 'CS-6621', 'bank_card', '退到绑定的银行卡'),
    ('C-3003', 'CS-5510', 'balance', '退回账户余额'),
)

BAD_KINDS = ('bad_type', 'bad_pattern', 'bad_enum', 'bad_range', 'missing_field', 'empty_string')


ScriptFn = Callable[[int, list[ModelMessage], AgentInfo], Awaitable[ModelResponse]]


class ScriptRouter:
    """FunctionModel target that delegates each request to the active case script."""

    def __init__(self) -> None:
        self.script: ScriptFn | None = None
        self.calls: int = 0

    async def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.calls += 1
        assert self.script is not None, 'ScriptRouter has no active script'
        return await self.script(self.calls, messages, info)


@dataclass
class CaseSpec:
    """One deterministic contract case identified by ``case_id`` and ``category``."""

    case_id: str
    category: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class CaseResult:
    """The outcome of running one contract case, with violations and measured metrics."""

    case_id: str
    category: str
    passed: bool
    violations: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    elapsed_ms: float = 0.0


def build_specs() -> list[CaseSpec]:
    """Deterministically generate exactly 300 case specs."""
    rng = random.Random(SCRIPT_SEED)
    specs: list[CaseSpec] = []
    counter = 0

    def add(category: str, params: dict[str, Any]) -> None:
        nonlocal counter
        counter += 1
        specs.append(CaseSpec(case_id=f'CS-{counter:04d}', category=category, params=params))

    for _ in range(CATEGORY_COUNTS[HAPPY_MULTI]):
        order = rng.choice(ORDER_POOL)
        fraction = rng.choice((1.0, 1.0, 0.5, 0.25))
        amount = round(order[2] * fraction, 2)
        add(
            HAPPY_MULTI,
            {
                'order_id': order[0],
                'customer_id': order[1],
                'refundable': order[2],
                'amount': amount,
                'reason': rng.choice(list(RefundReason)).value,
            },
        )
    for _ in range(CATEGORY_COUNTS[HAPPY_BATCH]):
        order = rng.choice(ORDER_POOL)
        add(
            HAPPY_BATCH,
            {
                'order_id': order[0],
                'customer_id': order[1],
                'amount': order[2],
                'reason': rng.choice(list(RefundReason)).value,
            },
        )
    for _ in range(CATEGORY_COUNTS[RECOVER]):
        order = rng.choice(ORDER_POOL)
        add(
            RECOVER,
            {
                'order_id': order[0],
                'customer_id': order[1],
                'amount': order[2],
                'reason': rng.choice(list(RefundReason)).value,
                'bad_kind': rng.choice(BAD_KINDS),
                'bad_count': rng.randint(1, 2),
            },
        )
    for _ in range(CATEGORY_COUNTS[EXHAUST_TOOL]):
        order = rng.choice(ORDER_POOL)
        add(EXHAUST_TOOL, {'order_id': order[0], 'customer_id': order[1], 'bad_kind': rng.choice(BAD_KINDS)})
    for _ in range(CATEGORY_COUNTS[EXHAUST_OUTPUT]):
        add(EXHAUST_OUTPUT, {})
    for category in (CANCEL_MODEL, CANCEL_TOOL, CANCEL_TIMEOUT):
        for index in range(CATEGORY_COUNTS[category]):
            add(category, {'seed': index})
    for index in range(CATEGORY_COUNTS[MEMORY_RECALL]):
        customer_id, case_number, channel, channel_text = MEMORIES[index % len(MEMORIES)]
        add(
            MEMORY_RECALL,
            {
                'customer_id': customer_id,
                'case_number': case_number,
                'channel': channel,
                'channel_text': channel_text,
            },
        )
    assert len(specs) == 300, len(specs)
    return specs


# --- response / message helpers -------------------------------------------------------


def output_response(info: AgentInfo, answer: AssistantAnswer) -> ModelResponse:
    """Build a model response that calls the structured output tool with ``answer``."""
    output_name = info.output_tools[0].name
    return ModelResponse(parts=[ToolCallPart(output_name, answer.model_dump_json())])


def call_response(calls: list[tuple[str, dict[str, Any] | str]]) -> ModelResponse:
    """Build a model response carrying the given function-tool calls."""
    parts = [
        ToolCallPart(name, args if isinstance(args, str) else json.dumps(args, ensure_ascii=False))
        for name, args in calls
    ]
    return ModelResponse(parts=parts)


def all_text(messages: list[ModelMessage]) -> str:
    """Concatenate the textual content of every part in a message list."""
    chunks: list[str] = []
    for message in messages:
        for part in message.parts:
            content = getattr(part, 'content', None)
            if isinstance(content, str):
                chunks.append(content)
            elif isinstance(content, BaseModel):
                chunks.append(str(content.model_dump(mode='json')))
    return '\n'.join(chunks)


def instructions_text(info: AgentInfo) -> str:
    """Render the resolved instructions (dynamic memory block) from AgentInfo."""
    instructions = getattr(info, 'instructions', None)
    if instructions is None:
        return ''
    if isinstance(instructions, str):
        return instructions
    if isinstance(instructions, (list, tuple)):
        chunks: list[str] = []
        for item in instructions:
            if isinstance(item, str):
                chunks.append(item)
            else:
                content = getattr(item, 'content', item)
                chunks.append(content if isinstance(content, str) else str(content))
        return '\n'.join(chunks)
    return str(instructions)


def find_tool_returns(messages: list[ModelMessage], tool_name: str) -> list[ToolReturnPart]:
    """Return all ``ToolReturnPart`` entries for ``tool_name`` in message order."""
    returns: list[ToolReturnPart] = []
    for message in messages:
        for part in message.parts:
            if isinstance(part, ToolReturnPart) and part.tool_name == tool_name:
                returns.append(part)
    return returns


def tool_return_json(part: ToolReturnPart) -> dict[str, Any] | None:
    """Parse a tool return's content as a JSON object, returning ``None`` when unavailable."""
    content = part.content
    if isinstance(content, dict):
        return content
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None
    if isinstance(content, BaseModel):
        dumped = content.model_dump(mode='json')
        return dumped if isinstance(dumped, dict) else None
    return None


def malformed_refund_args(kind: str, order_id: str) -> str:
    """Return a JSON argument string that violates the strict refund schema for ``kind``."""
    good = {'order_id': order_id, 'amount': 200.0, 'reason': 'damaged'}
    if kind == 'bad_type':
        return json.dumps({**good, 'amount': '二百'}, ensure_ascii=False)
    if kind == 'bad_pattern':
        return json.dumps({**good, 'order_id': 'X1'}, ensure_ascii=False)
    if kind == 'bad_enum':
        return json.dumps({**good, 'reason': 'maybe'}, ensure_ascii=False)
    if kind == 'bad_range':
        return json.dumps({**good, 'amount': -5.0}, ensure_ascii=False)
    if kind == 'missing_field':
        return json.dumps({'order_id': order_id, 'amount': 200.0}, ensure_ascii=False)
    if kind == 'empty_string':
        return json.dumps({**good, 'order_id': ''}, ensure_ascii=False)
    raise ValueError(f'unknown bad kind {kind}')


async def expect_run_cancelled(run_task: asyncio.Task[Any], *, timeout: float = 10.0) -> str | None:
    """Await a run task that a ``CancellationToken`` should cancel.

    Returns ``None`` when it raises :class:`RunCancelled`, otherwise a violation description.
    A task that ignores cancellation is force-cancelled and drained so later cases stay clean.
    """
    try:
        await asyncio.wait_for(run_task, timeout=timeout)
        return 'cancelled run returned normally instead of raising RunCancelled'
    except RunCancelled:
        return None
    except TimeoutError:
        run_task.cancel()
        try:
            await asyncio.wait_for(run_task, timeout=5)
        except BaseException:
            pass
        return 'cancelled run did not settle within the timeout'


# --- case runners ---------------------------------------------------------------------


class ContractHarness:
    """Owns the single reused assistant + router and runs all specs."""

    def __init__(self) -> None:
        self.router = ScriptRouter()
        self.model = FunctionModel(self.router)
        self.assistant = CustomerServiceAssistant(self.model, tool_retries=2, output_retries=2)

    async def run_spec(self, spec: CaseSpec) -> CaseResult:
        started = time.perf_counter()
        result = CaseResult(case_id=spec.case_id, category=spec.category, passed=True)
        try:
            runner = getattr(self, f'_run_{spec.category}')
            await runner(spec, result)
        except TimeoutError:
            result.passed = False
            result.violations.append('case exceeded 30s watchdog')
        except Exception as error:
            result.passed = False
            result.violations.append(f'unexpected {type(error).__name__}: {str(error)[:300]}')
        result.elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        if result.violations:
            result.passed = False
        return result

    def _new_session(self, spec: CaseSpec) -> CustomerSession:
        return CustomerSession(
            session_id=spec.case_id,
            backend=CustomerServiceBackend.seeded(),
        )

    async def _run_happy_multi(self, spec: CaseSpec, result: CaseResult) -> None:
        params = spec.params
        oid, cid, amount, reason = params['order_id'], params['customer_id'], params['amount'], params['reason']
        session = self._new_session(spec)

        async def script(call_no: int, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            order_returns = find_tool_returns(messages, 'get_order')
            refund_returns = [p for p in find_tool_returns(messages, 'request_refund') if p.outcome == 'success']
            if not order_returns:
                return call_response([('get_order', {'order_id': oid})])
            if not refund_returns:
                order_json = tool_return_json(order_returns[-1]) or {}
                derived = float(order_json.get('refundable_amount', amount))
                requested = round(min(amount, derived), 2)
                return call_response(
                    [
                        (
                            'request_refund',
                            {
                                'order_id': oid,
                                'amount': round(requested, 2),
                                'reason': reason,
                            },
                        )
                    ]
                )
            refund_json = tool_return_json(refund_returns[-1]) or {}
            rid = refund_json.get('refund_id', 'R-?')
            answer = AssistantAnswer(
                conclusion=f'已核对订单 {oid} 并发起退款 {amount:.2f} 元，退款单号 {rid}，将按原渠道退回。',
                status='action_taken',
                actions=[
                    ActionRecord(tool='get_order', ok=True, summary=f'核对订单 {oid} 可退金额'),
                    ActionRecord(tool='request_refund', ok=True, summary=f'退款 {rid} 已受理'),
                ],
                order_id=oid,
                refund_id=str(rid),
            )
            return output_response(info, answer)

        self.router.script = script
        self.router.calls = 0
        outcome = await self.assistant.run_turn_conclusion(
            session, f'帮我给订单 {oid} 退 {amount:.2f} 元，原因 {reason}', customer_id=cid
        )
        result.metrics['model_requests'] = self.router.calls
        result.metrics['get_order_calls'] = session.backend.tool_calls['get_order']
        result.metrics['refund_tool_executions'] = session.backend.tool_calls['request_refund']
        self._check_happy_chain(result, outcome, session, oid, amount, expect_calls=3, expect_batch=False)

    async def _run_happy_batch(self, spec: CaseSpec, result: CaseResult) -> None:
        params = spec.params
        oid, cid, amount, reason = params['order_id'], params['customer_id'], params['amount'], params['reason']
        session = self._new_session(spec)

        async def script(call_no: int, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if call_no == 1:
                return call_response(
                    [
                        ('get_order', {'order_id': oid}),
                        ('request_refund', {'order_id': oid, 'amount': amount, 'reason': reason}),
                    ]
                )
            refund_returns = [p for p in find_tool_returns(messages, 'request_refund') if p.outcome == 'success']
            refund_json = tool_return_json(refund_returns[-1]) if refund_returns else {}
            rid = refund_json.get('refund_id', 'R-?')
            answer = AssistantAnswer(
                conclusion=f'同一轮已完成订单 {oid} 的查询与退款 {amount:.2f} 元，退款单号 {rid}。',
                status='action_taken',
                actions=[
                    ActionRecord(tool='get_order', ok=True, summary='先查询订单'),
                    ActionRecord(tool='request_refund', ok=True, summary=f'后发起退款 {rid}'),
                ],
                order_id=oid,
                refund_id=str(rid),
            )
            return output_response(info, answer)

        self.router.script = script
        self.router.calls = 0
        outcome = await self.assistant.run_turn_conclusion(
            session, f'查一下订单 {oid} 并直接退款 {amount:.2f} 元', customer_id=cid
        )
        result.metrics['model_requests'] = self.router.calls
        self._check_happy_chain(result, outcome, session, oid, amount, expect_calls=2, expect_batch=True)

    def _check_happy_chain(
        self,
        result: CaseResult,
        outcome: Any,
        session: CustomerSession,
        oid: str,
        amount: float,
        *,
        expect_calls: int,
        expect_batch: bool,
    ) -> None:
        if outcome.status != 'completed' or outcome.answer is None:
            result.violations.append(f'expected completed answer, got {outcome.status}: {outcome.conclusion[:120]}')
            return
        conclusion = outcome.conclusion
        if not conclusion or not conclusion.strip() or conclusion in ('None', 'null'):
            result.violations.append('conclusion is empty')
        if oid not in conclusion:
            result.violations.append(f'conclusion missing order id {oid}: {conclusion[:120]}')
        if self.router.calls != expect_calls:
            result.violations.append(f'model requests {self.router.calls} != expected {expect_calls}')
        if session.backend.tool_calls['get_order'] != 1:
            result.violations.append(f'get_order executed {session.backend.tool_calls["get_order"]} times, expected 1')
        if session.backend.tool_calls['request_refund'] != 1:
            result.violations.append(
                f'request_refund executed {session.backend.tool_calls["request_refund"]} times, expected 1'
            )
        if len(session.backend.refunds) != 1:
            result.violations.append(f'expected exactly 1 refund, got {len(session.backend.refunds)}')
        else:
            record = next(iter(session.backend.refunds.values()))
            if abs(record.amount - amount) > 1e-9:
                result.violations.append(f'refund amount {record.amount} != requested {amount}')
            if not record.chain_verified:
                result.violations.append('refund did not verify the get_order chain snapshot')
        if session.chain.tools_in_order() != ['get_order', 'request_refund']:
            result.violations.append(f'chain order wrong: {session.chain.tools_in_order()}')
        if expect_batch:
            starts = [e.sequence for e in session.backend.events if e.tool == 'request_refund' and e.kind == 'start']
            ends = [e.sequence for e in session.backend.events if e.tool == 'get_order' and e.kind == 'end']
            if not starts or not ends or not (ends[-1] < starts[0]):
                result.violations.append('co-emitted tools did not run get_order before request_refund')

    async def _run_recover_bad_args(self, spec: CaseSpec, result: CaseResult) -> None:
        params = spec.params
        oid, cid, amount, reason = params['order_id'], params['customer_id'], params['amount'], params['reason']
        bad_kind, bad_count = params['bad_kind'], params['bad_count']
        session = self._new_session(spec)

        async def script(call_no: int, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if not find_tool_returns(messages, 'get_order'):
                return call_response([('get_order', {'order_id': oid})])
            retried = [p for p in find_tool_returns(messages, 'request_refund') if p.outcome == 'retried']
            success = [p for p in find_tool_returns(messages, 'request_refund') if p.outcome == 'success']
            if len(retried) < bad_count and not success:
                kind = bad_kind if len(retried) == 0 else BAD_KINDS[(len(retried) + 1) % len(BAD_KINDS)]
                return call_response([('request_refund', malformed_refund_args(kind, oid))])
            if not success:
                return call_response(
                    [
                        (
                            'request_refund',
                            {
                                'order_id': oid,
                                'amount': amount,
                                'reason': reason,
                            },
                        )
                    ]
                )
            refund_json = tool_return_json(success[-1]) or {}
            rid = refund_json.get('refund_id', 'R-?')
            answer = AssistantAnswer(
                conclusion=f'参数修正后已完成订单 {oid} 退款 {amount:.2f} 元，退款单号 {rid}。',
                status='action_taken',
                actions=[ActionRecord(tool='request_refund', ok=True, summary=f'重试后退款 {rid}')],
                order_id=oid,
                refund_id=str(rid),
            )
            return output_response(info, answer)

        self.router.script = script
        self.router.calls = 0
        outcome = await self.assistant.run_turn_conclusion(
            session, f'给订单 {oid} 退款 {amount:.2f} 元', customer_id=cid
        )
        history = session.history
        retried_parts = [p for p in find_tool_returns(history, 'request_refund') if p.outcome == 'retried']
        user_prompts = sum(1 for message in history for part in message.parts if isinstance(part, UserPromptPart))
        result.metrics.update(
            {
                'model_requests': self.router.calls,
                'retried_validation_parts': len(retried_parts),
                'get_order_executions': session.backend.tool_calls['get_order'],
                'refund_executions': session.backend.tool_calls['request_refund'],
                'user_prompt_copies': user_prompts,
                'step_local_requests': self.router.calls,
                'naive_rerun_requests': (bad_count + 1) * 2 + 1,
            }
        )
        if outcome.status != 'completed':
            result.violations.append(f'recovery expected completed, got {outcome.status}: {outcome.conclusion[:160]}')
        if len(retried_parts) != bad_count:
            result.violations.append(f'expected {bad_count} retried tool returns, got {len(retried_parts)}')
        if session.backend.tool_calls['get_order'] != 1:
            result.violations.append(
                f'earlier get_order re-executed {session.backend.tool_calls["get_order"]} times (whole-conversation rerun)'
            )
        if session.backend.tool_calls['request_refund'] != 1:
            result.violations.append(
                f'valid refund body should run once, ran {session.backend.tool_calls["request_refund"]}'
            )
        if user_prompts != 1:
            result.violations.append(
                f'original user prompt appears {user_prompts} times in history (conversation restarted)'
            )
        if self.router.calls != bad_count + 3:
            result.violations.append(
                f'model requests {self.router.calls} != {bad_count + 3} (only retry steps should be added)'
            )
        if len(session.backend.refunds) != 1:
            result.violations.append('recovery did not produce exactly one refund')

    async def _run_exhaust_tool_retries(self, spec: CaseSpec, result: CaseResult) -> None:
        params = spec.params
        oid, cid, bad_kind = params['order_id'], params['customer_id'], params['bad_kind']
        session = self._new_session(spec)

        async def script(call_no: int, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if not find_tool_returns(messages, 'get_order'):
                return call_response([('get_order', {'order_id': oid})])
            return call_response([('request_refund', malformed_refund_args(bad_kind, oid))])

        self.router.script = script
        self.router.calls = 0
        outcome = await self.assistant.run_turn_conclusion(session, f'给订单 {oid} 退款', customer_id=cid)
        result.metrics['model_requests'] = self.router.calls
        self._assert_explicit_failure(result, outcome, session, expected_tool_hint='request_refund')
        if session.backend.tool_calls['request_refund'] != 0:
            result.violations.append('failing-validation tool body must never execute')
        if not session.backend.escalations:
            result.violations.append('expected a manual-review escalation after exhaustion')

    async def _run_exhaust_output_retries(self, spec: CaseSpec, result: CaseResult) -> None:
        session = self._new_session(spec)
        invalid_output_name: str | None = None

        async def script(call_no: int, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal invalid_output_name
            invalid_output_name = info.output_tools[0].name
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        invalid_output_name,
                        json.dumps({'conclusion': '', 'status': 'resolved'}),
                    )
                ]
            )

        self.router.script = script
        self.router.calls = 0
        outcome = await self.assistant.run_turn_conclusion(session, '用结构化输出回答我')
        result.metrics['model_requests'] = self.router.calls
        result.metrics['output_tool'] = invalid_output_name or ''
        self._assert_explicit_failure(result, outcome, session, expected_tool_hint=None)
        if session.backend.tool_calls:
            result.violations.append(
                f'output-exhaustion case should not run function tools: {dict(session.backend.tool_calls)}'
            )

    def _assert_explicit_failure(
        self, result: CaseResult, outcome: Any, session: CustomerSession, *, expected_tool_hint: str | None
    ) -> None:
        if outcome.status != 'exhausted' or not outcome.retry_exhausted:
            result.violations.append(
                f'expected exhausted outcome, got status={outcome.status} flag={outcome.retry_exhausted}'
            )
        conclusion = (outcome.conclusion or '').strip()
        if len(conclusion) < 20:
            result.violations.append(f'exhaustion conclusion too short/empty: {conclusion!r}')
        if conclusion in ('None', 'null', ''):
            result.violations.append('exhaustion returned an empty conclusion')
        if '工单' not in conclusion or not outcome.escalation_id:
            result.violations.append('exhaustion conclusion must name the escalation ticket')
        if not session.backend.escalations:
            result.violations.append('no escalation record created')
        else:
            escalation = session.backend.escalations[-1]
            if outcome.escalation_id != escalation.escalation_id:
                result.violations.append('outcome escalation id does not match backend record')
            if expected_tool_hint and expected_tool_hint not in escalation.tool_name:
                result.violations.append(f'escalation tool {escalation.tool_name!r} does not name {expected_tool_hint}')
        if session.backend.refunds or session.backend.tickets:
            result.violations.append('exhausted turn must not commit refunds or tickets')

    async def _run_cancel_during_model(self, spec: CaseSpec, result: CaseResult) -> None:
        session = self._new_session(spec)
        started = asyncio.Event()
        cancelled_seen = False
        blocker = asyncio.Event()

        async def script(call_no: int, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal cancelled_seen
            started.set()
            try:
                await blocker.wait()
            except asyncio.CancelledError:
                cancelled_seen = True
                raise
            return ModelResponse(parts=[TextPart('unreachable')])

        self.router.script = script
        self.router.calls = 0
        token = CancellationToken()
        run_task = asyncio.create_task(self.assistant.run_turn(session, '帮我查一下订单', cancellation_token=token))
        await asyncio.wait_for(started.wait(), timeout=5)
        await asyncio.sleep(0.02)
        token.cancel()
        violation = await expect_run_cancelled(run_task)
        if violation:
            result.violations.append(violation)
        await asyncio.sleep(0.05)
        blocker.set()
        await asyncio.sleep(0.05)
        result.metrics.update(
            {
                'model_requests': self.router.calls,
                'model_coroutine_cancelled': cancelled_seen,
                'tool_executions': sum(session.backend.tool_calls.values()),
                'refund_commits': session.backend.refund_commits,
            }
        )
        if self.router.calls != 1:
            result.violations.append(f'model requests after cancel = {self.router.calls}, expected 1')
        if not cancelled_seen:
            result.violations.append('blocked model coroutine kept running after cancellation')
        if session.backend.tool_calls or session.backend.refunds:
            result.violations.append(
                f'backend side effects after cancel: {dict(session.backend.tool_calls)} refunds={len(session.backend.refunds)}'
            )

    async def _run_cancel_during_tool(self, spec: CaseSpec, result: CaseResult) -> None:
        session = self._new_session(spec)
        gate = asyncio.Event()
        session.backend.refund_gate = gate

        async def script(call_no: int, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return call_response(
                [
                    (
                        'request_refund',
                        {
                            'order_id': 'O-1001',
                            'amount': 200.0,
                            'reason': 'damaged',
                        },
                    )
                ]
            )

        self.router.script = script
        self.router.calls = 0
        token = CancellationToken()
        run_task = asyncio.create_task(self.assistant.run_turn(session, '立即退款', cancellation_token=token))
        await asyncio.wait_for(session.backend.refund_started.wait(), timeout=5)
        await asyncio.sleep(0.02)
        token.cancel()
        violation = await expect_run_cancelled(run_task)
        if violation:
            result.violations.append(f'cancelled tool run: {violation}')
        await asyncio.sleep(0.05)
        gate.set()
        await asyncio.sleep(0.1)
        result.metrics.update(
            {
                'model_requests': self.router.calls,
                'refund_commits': session.backend.refund_commits,
                'refund_records': len(session.backend.refunds),
                'tool_call_starts': session.backend.tool_calls['request_refund'],
            }
        )
        if self.router.calls != 1:
            result.violations.append(f'model requests after tool cancel = {self.router.calls}')
        if session.backend.refund_commits != 0 or session.backend.refunds:
            result.violations.append('in-flight refund committed after cancellation (background work continued)')

    async def _run_cancel_timeout_watchdog(self, spec: CaseSpec, result: CaseResult) -> None:
        session = self._new_session(spec)
        started = asyncio.Event()
        cancelled_seen = False
        blocker = asyncio.Event()

        async def script(call_no: int, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal cancelled_seen
            started.set()
            try:
                await blocker.wait()
            except asyncio.CancelledError:
                cancelled_seen = True
                raise
            return ModelResponse(parts=[TextPart('unreachable')])

        self.router.script = script
        self.router.calls = 0
        token = CancellationToken()

        async def watchdog() -> None:
            await asyncio.sleep(0.05)
            token.cancel()

        watch_task = asyncio.create_task(watchdog())
        run_task = asyncio.create_task(self.assistant.run_turn(session, '超时场景', cancellation_token=token))
        await asyncio.wait_for(started.wait(), timeout=5)
        violation = await expect_run_cancelled(run_task)
        if violation:
            result.violations.append(f'watchdog cancellation: {violation}')
        await watch_task
        await asyncio.sleep(0.05)
        blocker.set()
        result.metrics['model_requests'] = self.router.calls
        result.metrics['model_coroutine_cancelled'] = cancelled_seen
        if self.router.calls != 1 or not cancelled_seen:
            result.violations.append('timeout watchdog cancellation did not stop the model call')
        if session.backend.tool_calls:
            result.violations.append('timeout cancellation produced tool calls')

    async def _run_long_memory_recall(self, spec: CaseSpec, result: CaseResult) -> None:
        params = spec.params
        cid, case_number, channel, channel_text = (
            params['customer_id'],
            params['case_number'],
            params['channel'],
            params['channel_text'],
        )
        session = self._new_session(spec)
        session.memory.remember_facts(
            {
                'customer_id': cid,
                'case_number': case_number,
                'preferred_refund_channel': channel,
            }
        )
        session.memory.summary.add_line(f'客户 {cid} 在第 1 轮留下工单 {case_number}，要求{channel_text}。')
        saw_facts = False

        async def script(call_no: int, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal saw_facts
            context_text = all_text(messages) + '\n' + instructions_text(info)
            saw_facts = case_number in context_text and channel in context_text
            answer = AssistantAnswer(
                conclusion=f'您的工单号是 {case_number}，退款渠道偏好是{channel_text}，我已记下。',
                status='resolved',
            )
            return output_response(info, answer)

        self.router.script = script
        self.router.calls = 0
        outcome = await self.assistant.run_turn_conclusion(session, '我之前说的工单号和退款渠道是什么？')
        result.metrics.update({'saw_facts_in_request': saw_facts, 'model_requests': self.router.calls})
        if outcome.status != 'completed':
            result.violations.append(f'memory recall turn failed: {outcome.status} {outcome.conclusion[:120]}')
        if not saw_facts:
            result.violations.append('memory facts were not injected into the model request')
        if case_number not in outcome.conclusion or channel_text not in outcome.conclusion:
            result.violations.append('answer did not carry the remembered early-session facts')


async def run_contract_suite() -> tuple[list[CaseResult], dict[str, int]]:
    """Run all 300 cases and return the results plus per-category pass counts."""
    harness = ContractHarness()
    specs = build_specs()
    results: list[CaseResult] = []
    for spec in specs:
        results.append(await harness.run_spec(spec))
    category_stats: dict[str, int] = {}
    for result in results:
        key = f'{result.category}:{"pass" if result.passed else "fail"}'
        category_stats[key] = category_stats.get(key, 0) + 1
    return results, category_stats
