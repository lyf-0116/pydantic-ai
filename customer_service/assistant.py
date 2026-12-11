"""The customer-service assistant facade.

The :class:`CustomerServiceAssistant` builds its Pydantic AI ``Agent`` exactly once and reuses
it across all conversations; per-conversation state (bounded history, memory, chain ledger and
the service backend) travels in :class:`CustomerDeps`.

The runtime guarantees map to the production incidents this module exists to prevent:

- malformed tool arguments are retried by the agent loop at the tool step
  (``ToolReturnPart(outcome='retried')``), never by restarting the whole conversation;
- dependent tools chain through the loop and the run-scoped :class:`ChainLedger`, with the
  downstream refund tool declared ``sequential=True`` for co-emitted calls;
- cancellation token propagation cancels the driving task, in-flight model requests and tool
  tasks, so no further calls or billed units are produced;
- after the retry budget is exhausted the facade returns an explicit, non-empty customer
  conclusion and files a manual-review escalation instead of an empty answer.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Literal

from pydantic_ai import Agent, AgentRunResult, CancellationToken, RunContext, Tool
from pydantic_ai.exceptions import RunCancelled, ToolFailedError, UnexpectedModelBehavior
from pydantic_ai.models import Model

from . import tools as tool_module
from .deps import CustomerDeps, CustomerSession
from .memory import retain_history
from .schemas import AssistantAnswer

TurnStatus = Literal['completed', 'exhausted', 'failed', 'cancelled']

_TOOL_NAME_RE = re.compile(r"Tool '([^']+)'")
_BUDGET_RE = re.compile(r'max retries count of (\d+)')


def memory_instructions(ctx: RunContext[CustomerDeps]) -> str:
    """Dynamic instructions: the bounded long-term memory snapshot for this session."""
    return ctx.deps.memory.snapshot_instructions()


@dataclasses.dataclass
class TurnOutcome:
    """The explicit result of one customer-service turn."""

    status: TurnStatus
    conclusion: str
    session: CustomerSession
    answer: AssistantAnswer | None = None
    error_type: str | None = None
    retry_exhausted: bool = False
    escalation_id: str | None = None


class CustomerServiceAssistant:
    """Reusable customer-service agent with strict tools and structured output."""

    def __init__(
        self,
        model: Model | str,
        *,
        tool_retries: int = 2,
        output_retries: int = 2,
        max_working_messages: int = 24,
    ) -> None:
        tools = [
            tool_module.get_customer,
            tool_module.get_order,
            tool_module.list_customer_orders,
            Tool(tool_module.request_refund, sequential=True),
            tool_module.create_ticket,
        ]
        self._agent: Agent[CustomerDeps, AssistantAnswer] = Agent(
            model,
            deps_type=CustomerDeps,
            output_type=AssistantAnswer,
            retries={'tools': tool_retries, 'output': output_retries},
            instructions=memory_instructions,
            tools=tools,
            name='customer-service-assistant',
        )
        self._tool_retries = tool_retries
        self._output_retries = output_retries
        self._max_working_messages = max_working_messages

    @property
    def agent(self) -> Agent[CustomerDeps, AssistantAnswer]:
        return self._agent

    async def run_turn(
        self,
        session: CustomerSession,
        user_text: str,
        *,
        cancellation_token: CancellationToken | None = None,
    ) -> AgentRunResult[AssistantAnswer]:
        """Run one Q&A through the framework loop and advance the session history.

        Cancellation is not swallowed: a first-party cancel surfaces as
        :class:`RunCancelled` to the caller, matching the rest of Pydantic AI.
        """
        session.memory.max_working_messages = self._max_working_messages
        deps = CustomerDeps(
            backend=session.backend,
            memory=session.memory,
            chain=session.chain,
        )
        result = await self._agent.run(
            user_text,
            deps=deps,
            message_history=session.history or None,
            cancellation_token=cancellation_token,
        )
        session.turns += 1
        session.history = retain_history(list(result.all_messages()), session.memory)
        session.memory.observe_turn(user_text=user_text, answer_text=result.output.conclusion)
        return result

    async def run_turn_conclusion(
        self,
        session: CustomerSession,
        user_text: str,
        *,
        cancellation_token: CancellationToken | None = None,
        customer_id: str | None = None,
    ) -> TurnOutcome:
        """Run a turn and always return an explicit conclusion.

        Retry exhaustion (tool or structured output) becomes a ``failed``/``exhausted``
        :class:`TurnOutcome` with a non-empty customer-facing message and a manual-review
        escalation. Cancellation still propagates as :class:`RunCancelled`.
        """
        try:
            result = await self.run_turn(session, user_text, cancellation_token=cancellation_token)
        except RunCancelled:
            raise
        except (UnexpectedModelBehavior, ToolFailedError) as error:
            return await self._exhausted_outcome(session, user_text, error, customer_id)

        answer = result.output
        return TurnOutcome(
            status='completed',
            conclusion=answer.conclusion,
            session=session,
            answer=answer,
        )

    async def run_turn_report(
        self,
        session: CustomerSession,
        user_text: str,
        *,
        cancellation_token: CancellationToken | None = None,
    ) -> TurnOutcome:
        """Like :meth:`run_turn_conclusion`, but also maps cancellation to a result object."""
        try:
            return await self.run_turn_conclusion(session, user_text, cancellation_token=cancellation_token)
        except RunCancelled:
            return TurnOutcome(
                status='cancelled',
                conclusion='本次问答已被取消，已停止后续模型请求与工具调用，不会继续产生费用。',
                session=session,
                error_type='RunCancelled',
            )

    async def _exhausted_outcome(
        self,
        session: CustomerSession,
        user_text: str,
        error: Exception,
        customer_id: str | None,
    ) -> TurnOutcome:
        tool_name, budget = _describe_retry_exhaustion(error, self._tool_retries)
        customer_hint = customer_id or _extract_customer_id(user_text)
        escalation = await session.backend.escalate(
            tool_name=tool_name,
            reason=f'{type(error).__name__}: {error}',
            attempt_count=budget + 1,
            customer_id=customer_hint,
        )
        conclusion = (
            f'抱歉，这个请求我没能自动完成：工具 {tool_name} 的参数经过 {budget} 次修正尝试后'
            '仍不符合声明的格式要求，系统已停止重试以避免重复计费。'
            f'我已创建人工处理工单 {escalation.escalation_id}，客服会尽快核对并继续处理；'
            '在此之前不会执行退款等资金操作，也不会返回空结果。'
        )
        session.memory.observe_turn(user_text=user_text, answer_text=conclusion)
        return TurnOutcome(
            status='exhausted',
            conclusion=conclusion,
            session=session,
            error_type=type(error).__name__,
            retry_exhausted=True,
            escalation_id=escalation.escalation_id,
        )


def _describe_retry_exhaustion(error: Exception, default_budget: int) -> tuple[str, int]:
    """Walk the exception chain to name the exhausted tool and its retry budget."""
    current: BaseException | None = error
    message = str(error)
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        message = f'{message}\n{current}'
        current = current.__cause__ or current.__context__
    tool_match = _TOOL_NAME_RE.search(message)
    tool_name = tool_match.group(1) if tool_match else '结构化输出'
    budget_match = _BUDGET_RE.search(message)
    budget = int(budget_match.group(1)) if budget_match else default_budget
    return tool_name, budget


def _extract_customer_id(text: str) -> str | None:
    match = re.search(r'C-\d{3,}', text)
    return match.group(0) if match else None


def build_assistant(
    model: Model | str,
    *,
    tool_retries: int = 2,
    output_retries: int = 2,
) -> CustomerServiceAssistant:
    """Construct the reusable assistant used by the benchmark and the test suite."""
    return CustomerServiceAssistant(model, tool_retries=tool_retries, output_retries=output_retries)
