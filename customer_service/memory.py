"""Bounded long-session memory for the customer-service assistant.

A naive session keeps every message forever: retained memory grows linearly with the number
of rounds and the model eventually loses early facts once the context window is truncated.
This module keeps the recent verbatim turn window plus two bounded structures:

- a fact ledger of structured, high-value facts (order/customer/case ids, refund channel);
- a capped rolling summary of the folded older turns.

Both are injected into every request through the agent's dynamic instructions, so facts from
round one are still available at round twenty while per-session retained state stays O(window).
"""

from __future__ import annotations

import re
from collections import OrderedDict
from typing import Any

from pydantic import BaseModel

from pydantic_ai.messages import ModelMessage, ModelRequest, TextPart, ToolReturnPart, UserPromptPart

MAX_LEDGER_FACTS = 128
MAX_SUMMARY_CHARS = 1600
MAX_WORKING_MESSAGES = 24

_CASE_NUMBER_RE = re.compile(r'CS-\d{4,}')
_ORDER_ID_RE = re.compile(r'O-\d{4,}')
_CUSTOMER_ID_RE = re.compile(r'C-\d{3,}')
_REFUND_CHANNEL_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r'原路退回|原支付(?:账户|方式|渠道)?|退回原(?:支付|账户)'), 'original_payment'),
    (re.compile(r'银行卡|储蓄卡|信用卡'), 'bank_card'),
    (re.compile(r'余额|账户余额'), 'balance'),
)


def text_of_content(content: Any) -> str:
    """Best-effort plain-text extraction from a message part content value."""
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    if isinstance(content, (int, float, bool)):
        return str(content)
    if isinstance(content, BaseException):
        return str(content)
    if isinstance(content, BaseModel):
        try:
            dumped = content.model_dump(mode='json')
        except Exception:
            return str(content)
        if isinstance(dumped, str):
            return dumped
        return str(dumped)
    if isinstance(content, (list, tuple)):
        return ' '.join(text_of_content(item) for item in content)
    return str(content)


def message_text(message: ModelMessage) -> str:
    """Extract all readable text from one model message."""
    chunks: list[str] = []
    for part in message.parts:
        if isinstance(part, (TextPart, UserPromptPart, ToolReturnPart)):
            chunks.append(text_of_content(getattr(part, 'content', '')))
    return '\n'.join(chunk for chunk in chunks if chunk)


def extract_facts(text: str) -> dict[str, str]:
    """Extract durable customer-service facts from a piece of conversation text."""
    facts: dict[str, str] = {}
    if match := _CASE_NUMBER_RE.search(text):
        facts['case_number'] = match.group(0)
    if match := _ORDER_ID_RE.search(text):
        facts['order_id'] = match.group(0)
    if match := _CUSTOMER_ID_RE.search(text):
        facts['customer_id'] = match.group(0)
    for pattern, channel in _REFUND_CHANNEL_PATTERNS:
        if pattern.search(text):
            facts['preferred_refund_channel'] = channel
            break
    return facts


class FactLedger:
    """Bounded key/value store of facts that must survive context compaction."""

    def __init__(self, max_facts: int = MAX_LEDGER_FACTS) -> None:
        self._facts: OrderedDict[str, str] = OrderedDict()
        self._max_facts = max_facts

    def remember(self, facts: dict[str, str]) -> None:
        for key, value in facts.items():
            self._facts[key] = value
            self._facts.move_to_end(key)
        while len(self._facts) > self._max_facts:
            self._facts.popitem(last=False)

    def as_dict(self) -> dict[str, str]:
        return dict(self._facts)

    def __len__(self) -> int:
        return len(self._facts)


class RollingSummary:
    """Capped rolling digest of folded conversation turns."""

    def __init__(self, max_chars: int = MAX_SUMMARY_CHARS) -> None:
        self._lines: list[str] = []
        self._max_chars = max_chars

    def add_line(self, line: str) -> None:
        line = re.sub(r'\s+', ' ', line).strip()
        if not line:
            return
        self._lines.append(line[:300])
        self._trim()

    def _trim(self) -> None:
        while self._lines and sum(len(line) + 1 for line in self._lines) > self._max_chars:
            self._lines.pop(0)

    def render(self) -> str:
        return '；'.join(self._lines)

    def __len__(self) -> int:
        return len(self.render())


class ConversationMemory:
    """Bounded memory for one customer conversation."""

    def __init__(
        self,
        *,
        max_working_messages: int = MAX_WORKING_MESSAGES,
        max_summary_chars: int = MAX_SUMMARY_CHARS,
    ) -> None:
        self.ledger = FactLedger()
        self.summary = RollingSummary(max_chars=max_summary_chars)
        self.max_working_messages = max_working_messages
        self.folded_turns = 0

    def remember_facts(self, facts: dict[str, str]) -> None:
        self.ledger.remember(facts)

    def observe_turn(self, *, user_text: str, answer_text: str) -> None:
        """Extract durable facts from a completed turn."""
        self.ledger.remember(extract_facts(user_text))
        self.ledger.remember(extract_facts(answer_text))

    def snapshot_instructions(self) -> str:
        """Render the memory block injected into every model request."""
        facts = self.ledger.as_dict()
        fact_lines = '\n'.join(f'- {key}={value}' for key, value in facts.items()) or '- （暂无已确认的长期事实）'
        summary = self.summary.render() or '（尚无更早轮次的摘要）'
        return (
            '【客服会话长期记忆】以下事实来自本会话更早的轮次，由会话层维护；'
            '当用户询问此前说过的信息时，必须以这里的记录为准，不得说不记得。\n'
            f'关键事实：\n{fact_lines}\n'
            f'更早轮次摘要：{summary}'
        )

    def fold_messages(self, messages: list[ModelMessage]) -> list[ModelMessage]:
        """Digest and drop complete oldest turn units until ``messages`` fits the window.

        A turn unit starts at a ``ModelRequest`` carrying a ``UserPromptPart`` and ends just
        before the next such request, so removing a prefix never leaves a dangling tool call.
        """
        kept = list(messages)
        while len(kept) > self.max_working_messages:
            cut = self._next_user_turn_index(kept, start=1)
            if cut is None:
                break
            folded = kept[:cut]
            self._digest(folded)
            self.folded_turns += 1
            kept = kept[cut:]
        return kept

    @staticmethod
    def _next_user_turn_index(messages: list[ModelMessage], *, start: int) -> int | None:
        for index in range(start, len(messages)):
            message = messages[index]
            if isinstance(message, ModelRequest) and any(isinstance(part, UserPromptPart) for part in message.parts):
                return index
        return None

    def _digest(self, messages: list[ModelMessage]) -> None:
        for message in messages:
            text = message_text(message)
            if text:
                self.summary.add_line(text[:240])
                self.ledger.remember(extract_facts(text))


def retain_history(messages: list[ModelMessage], memory: ConversationMemory) -> list[ModelMessage]:
    """Convenience wrapper used by the assistant after each run."""
    return memory.fold_messages(messages)
