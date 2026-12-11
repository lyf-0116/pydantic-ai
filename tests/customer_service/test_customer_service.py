"""Focused offline tests for the customer-service guarantees.

All tests drive the real :class:`CustomerServiceAssistant` through Pydantic AI with a
scripted ``FunctionModel``; no network or API key is involved. The exhaustive 300-case
contract runs in ``test_contract_suite.py`` and ``python -m customer_service.benchmark``.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from customer_service.assistant import CustomerServiceAssistant
from customer_service.deps import CustomerSession
from customer_service.scenarios import (
    ScriptRouter,
    call_response,
    find_tool_returns,
    instructions_text,
    malformed_refund_args,
    output_response,
    tool_return_json,
)
from customer_service.schemas import AssistantAnswer
from customer_service.services import CustomerServiceBackend
from pydantic_ai import CancellationToken
from pydantic_ai.exceptions import RunCancelled
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

ScriptFn = Callable[[int, list[ModelMessage], AgentInfo], Awaitable[ModelResponse]]


def build_assistant(script: ScriptFn, **kwargs: Any) -> tuple[CustomerServiceAssistant, ScriptRouter]:
    router = ScriptRouter()
    router.script = script
    return CustomerServiceAssistant(FunctionModel(router), **kwargs), router


def seeded_session() -> CustomerSession:
    return CustomerSession(session_id='pytest', backend=CustomerServiceBackend.seeded())


async def test_invalid_tool_args_retry_only_that_step() -> None:
    oid = 'O-1001'

    async def script(call_no: int, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not find_tool_returns(messages, 'get_order'):
            return call_response([('get_order', {'order_id': oid})])
        retried = [p for p in find_tool_returns(messages, 'request_refund') if p.outcome == 'retried']
        success = [p for p in find_tool_returns(messages, 'request_refund') if p.outcome == 'success']
        if len(retried) == 0 and not success:
            return call_response([('request_refund', malformed_refund_args('bad_type', oid))])
        if not success:
            return call_response([('request_refund', {'order_id': oid, 'amount': 200.0, 'reason': 'damaged'})])
        refund = tool_return_json(success[-1]) or {}
        return output_response(
            info,
            AssistantAnswer(
                conclusion=f'退款完成，单号 {refund.get("refund_id")}',
                status='action_taken',
                order_id=oid,
                refund_id=str(refund.get('refund_id')),
            ),
        )

    assistant, router = build_assistant(script)
    session = seeded_session()
    outcome = await assistant.run_turn_conclusion(session, f'给订单 {oid} 退款 200 元')

    assert outcome.status == 'completed'
    assert outcome.conclusion and outcome.conclusion.strip()
    assert router.calls == 4
    assert session.backend.tool_calls['get_order'] == 1
    assert session.backend.tool_calls['request_refund'] == 1
    retried = [p for p in find_tool_returns(session.history, 'request_refund') if p.outcome == 'retried']
    assert len(retried) == 1
    user_prompts = [p for m in session.history for p in m.parts if type(p).__name__ == 'UserPromptPart']
    assert len(user_prompts) == 1
    assert len(session.backend.refunds) == 1
    assert next(iter(session.backend.refunds.values())).chain_verified is True


async def test_co_emitted_tools_chain_results_with_barrier() -> None:
    async def script(call_no: int, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if call_no == 1:
            return call_response(
                [
                    ('get_order', {'order_id': 'O-1001'}),
                    ('request_refund', {'order_id': 'O-1001', 'amount': 200.0, 'reason': 'damaged'}),
                ]
            )
        refunds = [p for p in find_tool_returns(messages, 'request_refund') if p.outcome == 'success']
        refund = tool_return_json(refunds[-1]) or {}
        return output_response(
            info,
            AssistantAnswer(
                conclusion=f'同轮链式处理完成 {refund.get("refund_id")}',
                status='action_taken',
            ),
        )

    assistant, router = build_assistant(script)
    session = seeded_session()
    outcome = await assistant.run_turn_conclusion(session, '查询 O-1001 并退款')

    assert outcome.status == 'completed'
    assert router.calls == 2
    assert session.chain.tools_in_order() == ['get_order', 'request_refund']
    get_end = [e.sequence for e in session.backend.events if e.tool == 'get_order' and e.kind == 'end']
    refund_start = [e.sequence for e in session.backend.events if e.tool == 'request_refund' and e.kind == 'start']
    assert get_end and refund_start and get_end[-1] < refund_start[0]
    assert next(iter(session.backend.refunds.values())).chain_verified is True


async def test_multi_step_chain_second_tool_uses_first_result() -> None:
    async def script(call_no: int, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        orders = find_tool_returns(messages, 'get_order')
        if not orders:
            return call_response([('get_order', {'order_id': 'O-2001'})])
        order = tool_return_json(orders[-1]) or {}
        amount = order['refundable_amount']
        refunds = [p for p in find_tool_returns(messages, 'request_refund') if p.outcome == 'success']
        if not refunds:
            return call_response(
                [
                    (
                        'request_refund',
                        {
                            'order_id': 'O-2001',
                            'amount': amount,
                            'reason': 'not_as_described',
                        },
                    )
                ]
            )
        return output_response(
            info,
            AssistantAnswer(
                conclusion=f'按订单可退金额 {amount} 退款成功',
                status='action_taken',
            ),
        )

    assistant, _ = build_assistant(script)
    session = seeded_session()
    outcome = await assistant.run_turn_conclusion(session, 'O-2001 能退多少退多少')

    assert outcome.status == 'completed'
    record = next(iter(session.backend.refunds.values()))
    assert record.amount == 88.5
    assert record.chain_verified is True


async def test_tool_retry_exhaustion_returns_explicit_conclusion() -> None:
    async def script(call_no: int, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not find_tool_returns(messages, 'get_order'):
            return call_response([('get_order', {'order_id': 'O-1001'})])
        return call_response([('request_refund', malformed_refund_args('bad_enum', 'O-1001'))])

    assistant, router = build_assistant(script, tool_retries=1, output_retries=1)
    session = seeded_session()
    outcome = await assistant.run_turn_conclusion(session, '给 O-1001 退款', customer_id='C-1001')

    assert outcome.status == 'exhausted'
    assert outcome.retry_exhausted is True
    assert len(outcome.conclusion) >= 20
    assert outcome.conclusion not in ('', 'None', 'null')
    assert outcome.escalation_id and outcome.escalation_id in {e.escalation_id for e in session.backend.escalations}
    assert '工单' in outcome.conclusion
    assert session.backend.tool_calls['request_refund'] == 0
    assert session.backend.refunds == {}
    assert router.calls == 3


async def test_output_retry_exhaustion_returns_explicit_conclusion() -> None:
    async def script(call_no: int, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name,
                    json.dumps(
                        {
                            'conclusion': '',
                            'status': 'resolved',
                        }
                    ),
                )
            ]
        )

    assistant, _ = build_assistant(script, tool_retries=1, output_retries=1)
    session = seeded_session()
    outcome = await assistant.run_turn_conclusion(session, '回答我')

    assert outcome.status == 'exhausted'
    assert outcome.conclusion and '工单' in outcome.conclusion
    assert session.backend.escalations
    assert session.backend.tool_calls == {}


async def test_cancel_during_model_stops_further_calls() -> None:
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

    assistant, router = build_assistant(script)
    session = seeded_session()
    token = CancellationToken()
    run_task = asyncio.create_task(assistant.run_turn(session, '查订单', cancellation_token=token))
    await asyncio.wait_for(started.wait(), timeout=5)
    await asyncio.sleep(0.02)
    token.cancel()
    with pytest.raises(RunCancelled):
        await asyncio.wait_for(run_task, timeout=10)
    await asyncio.sleep(0.05)
    blocker.set()
    await asyncio.sleep(0.05)

    assert cancelled_seen is True
    assert router.calls == 1
    assert session.backend.tool_calls == {}
    assert session.backend.refunds == {}


async def test_cancel_during_tool_never_commits_refund() -> None:
    gate = asyncio.Event()
    session = seeded_session()
    session.backend.refund_gate = gate

    async def script(call_no: int, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return call_response([('request_refund', {'order_id': 'O-1001', 'amount': 200.0, 'reason': 'damaged'})])

    assistant, router = build_assistant(script)
    token = CancellationToken()
    run_task = asyncio.create_task(assistant.run_turn(session, '退款', cancellation_token=token))
    await asyncio.wait_for(session.backend.refund_started.wait(), timeout=5)
    await asyncio.sleep(0.02)
    token.cancel()
    with pytest.raises(RunCancelled):
        await asyncio.wait_for(run_task, timeout=10)
    gate.set()
    await asyncio.sleep(0.1)

    assert router.calls == 1
    assert session.backend.refund_commits == 0
    assert session.backend.refunds == {}


async def test_memory_snapshot_reaches_model_instructions() -> None:
    session = seeded_session()
    session.memory.remember_facts(
        {
            'customer_id': 'C-1001',
            'case_number': 'CS-7788',
            'preferred_refund_channel': 'original_payment',
        }
    )
    seen: dict[str, bool] = {}

    async def script(call_no: int, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        instructions = instructions_text(info)
        seen['facts'] = 'CS-7788' in instructions and 'original_payment' in instructions
        return output_response(
            info,
            AssistantAnswer(
                conclusion='工单 CS-7788，原路退回。',
                status='resolved',
            ),
        )

    assistant, _ = build_assistant(script)
    outcome = await assistant.run_turn_conclusion(session, '我之前的工单号是多少？')

    assert outcome.status == 'completed'
    assert seen['facts'] is True
    assert 'CS-7788' in outcome.conclusion
