"""Acceptance gates for the customer-service assistant.

Running ``python -m customer_service.benchmark`` executes, fully offline:

1. the 300-case contract suite (all five guarantees, every case must pass);
2. the per-turn overhead gate (target median <= 20 ms, hard acceptance p95 <= 35 ms);
3. the 20-round long-session memory gate (early facts recalled, bounded retained state,
   process RSS growth <= 15%).

It prints a readable report, writes JSON to ``artifacts/customer_service_report.json`` and
exits non-zero if any gate or case fails.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import statistics
import sys
import time
import tracemalloc
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel

from .assistant import CustomerServiceAssistant
from .deps import CustomerSession
from .scenarios import CaseResult, ScriptRouter, instructions_text, output_response, run_contract_suite
from .schemas import AssistantAnswer

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = REPO_ROOT / 'artifacts' / 'customer_service_report.json'

OVERHEAD_TARGET_MEDIAN_MS = 20.0
OVERHEAD_ACCEPT_P95_MS = 35.0
MEMORY_RSS_GROWTH_LIMIT = 1.15
SESSION_STEADY_GROWTH_LIMIT_BYTES = 128 * 1024
SESSION_SIZE_CAP_BYTES = 1024 * 1024
LONG_SESSION_ROUNDS = 20


@dataclass
class GateResult:
    """The pass/fail outcome and measured metrics for one acceptance gate."""

    name: str
    passed: bool
    detail: str
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class FullReport:
    """The aggregate 300-case contract result plus the performance and memory gates."""

    ok: bool
    total_cases: int
    passed_cases: int
    failed_cases: int
    category_stats: dict[str, int]
    cases: list[CaseResult]
    gates: list[GateResult]

    def to_json(self) -> dict[str, Any]:
        return {
            'ok': self.ok,
            'total_cases': self.total_cases,
            'passed_cases': self.passed_cases,
            'failed_cases': self.failed_cases,
            'category_stats': self.category_stats,
            'gates': [asdict(gate) for gate in self.gates],
            'cases': [asdict(case) for case in self.cases],
        }


def _percentile(samples: list[float], percentile: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    index = min(len(ordered) - 1, max(0, int(round((percentile / 100) * (len(ordered) - 1)))))
    return ordered[index]


def _rss_kb() -> int:
    """Read current resident set size from /proc (Linux evaluation environment)."""
    try:
        for line in Path('/proc/self/status').read_text(encoding='utf-8').splitlines():
            if line.startswith('VmRSS:'):
                return int(line.split()[1])
    except OSError:
        return 0
    return 0


def deep_size(value: Any, seen: set[int] | None = None) -> int:
    """Approximate retained byte size of a session object graph (shared refs counted once)."""
    if seen is None:
        seen = set()
    value_id = id(value)
    if value_id in seen:
        return 0
    seen.add(value_id)
    if isinstance(value, (str, bytes, bytearray)):
        return len(value)
    if isinstance(value, (int, float, bool)) or value is None:
        return sys.getsizeof(value)
    total = sys.getsizeof(value)
    if isinstance(value, dict):
        for key, item in value.items():
            total += deep_size(key, seen) + deep_size(item, seen)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            total += deep_size(item, seen)
    elif hasattr(value, '__dict__'):
        total += deep_size(vars(value), seen)
    elif hasattr(value, '__dataclass_fields__'):
        for field_name in getattr(value, '__dataclass_fields__'):
            total += deep_size(getattr(value, field_name, None), seen)
    return total


async def _trivial_answer_script(call_no: int, messages: list[ModelMessage], info: AgentInfo) -> Any:
    return output_response(
        info,
        AssistantAnswer(conclusion='好的，已为您处理完毕。', status='resolved'),
    )


async def run_overhead_gate(*, samples: int = 300, warmup: int = 30) -> GateResult:
    """Measure reused-agent per-Q&A overhead and the naive rebuild anti-pattern."""
    router = ScriptRouter()
    router.script = _trivial_answer_script
    assistant = CustomerServiceAssistant(FunctionModel(router))

    for _ in range(warmup):
        await assistant.run_turn(CustomerSession(session_id='warmup'), 'ping')

    timings_ms: list[float] = []
    for index in range(samples):
        session = CustomerSession(session_id=f'overhead-{index}')
        started = time.perf_counter_ns()
        await assistant.run_turn(session, 'ping')
        timings_ms.append((time.perf_counter_ns() - started) / 1_000_000)

    naive_timings_ms: list[float] = []
    for index in range(40):
        session = CustomerSession(session_id=f'naive-{index}')
        started = time.perf_counter_ns()
        naive_router = ScriptRouter()
        naive_router.script = _trivial_answer_script
        naive_assistant = CustomerServiceAssistant(FunctionModel(naive_router))
        await naive_assistant.run_turn(session, 'ping')
        naive_timings_ms.append((time.perf_counter_ns() - started) / 1_000_000)

    median_ms = statistics.median(timings_ms)
    p95_ms = _percentile(timings_ms, 95)
    mean_ms = statistics.fmean(timings_ms)
    max_ms = max(timings_ms)
    naive_median_ms = statistics.median(naive_timings_ms)
    passed = median_ms <= OVERHEAD_TARGET_MEDIAN_MS and p95_ms <= OVERHEAD_ACCEPT_P95_MS
    detail = (
        f'reused assistant per-turn median={median_ms:.3f}ms p95={p95_ms:.3f}ms '
        f'mean={mean_ms:.3f}ms max={max_ms:.3f}ms; naive per-turn agent rebuild '
        f'median={naive_median_ms:.3f}ms; gates median<= {OVERHEAD_TARGET_MEDIAN_MS:.0f}ms, '
        f'p95<= {OVERHEAD_ACCEPT_P95_MS:.0f}ms'
    )
    return GateResult(
        name='per_turn_overhead',
        passed=passed,
        detail=detail,
        metrics={
            'samples': samples,
            'median_ms': round(median_ms, 4),
            'p95_ms': round(p95_ms, 4),
            'mean_ms': round(mean_ms, 4),
            'max_ms': round(max_ms, 4),
            'naive_rebuild_median_ms': round(naive_median_ms, 4),
            'target_median_max_ms': OVERHEAD_TARGET_MEDIAN_MS,
            'accept_p95_max_ms': OVERHEAD_ACCEPT_P95_MS,
        },
    )


async def run_memory_gate(*, rounds: int = LONG_SESSION_ROUNDS) -> GateResult:
    """Run a 20-round session and check recall plus bounded memory growth."""
    router = ScriptRouter()
    state: dict[str, Any] = {
        'round': 0,
        'recall_seen_fact': False,
        'recall_answer_ok': False,
    }
    secret_case = 'CS-7788'
    secret_channel_text = '原路退回原支付账户'

    async def memory_script(call_no: int, messages: list[ModelMessage], info: AgentInfo) -> Any:
        context = '\n'.join(
            str(getattr(part, 'content', ''))
            for message in messages
            for part in message.parts
            if isinstance(getattr(part, 'content', None), str)
        )
        context += '\n' + instructions_text(info)
        if state['round'] == rounds:
            state['recall_seen_fact'] = secret_case in context and 'original_payment' in context
            answer = AssistantAnswer(
                conclusion=f'您第 1 轮留下的工单号是 {secret_case}，退款要求{secret_channel_text}。',
                status='resolved',
            )
            state['recall_answer_ok'] = secret_case in answer.conclusion
        else:
            answer = AssistantAnswer(
                conclusion=f'第 {state["round"]} 轮已记录，继续为您服务。',
                status='resolved',
            )
        return output_response(info, answer)

    router.script = memory_script
    assistant = CustomerServiceAssistant(FunctionModel(router))
    session = CustomerSession(session_id='long-session-20')

    tracemalloc.start(25)
    gc.collect()
    rss_before_kb = _rss_kb()
    traced_by_round: list[int] = []
    session_sizes: list[int] = []

    filler_texts = [
        '我还有个问题，物流大概什么时候到？',
        '好的，知道了。',
        '帮我备注一下尽快发货。',
        '你们的退货政策是什么？',
        '那我再想想，先不用处理。',
        '谢谢，服务不错。',
    ]
    for round_index in range(1, rounds + 1):
        state['round'] = round_index
        if round_index == 1:
            user_text = f'我是客户 C-1001，我的工单号是 {secret_case}，这次退款请{secret_channel_text}，请务必记住。'
        elif round_index == rounds:
            user_text = '我之前说的工单号和退款方式是什么？请直接回答。'
        else:
            user_text = f'第{round_index}轮：{filler_texts[round_index % len(filler_texts)]}'
        outcome = await assistant.run_turn_conclusion(session, user_text)
        if outcome.status != 'completed':
            tracemalloc.stop()
            return GateResult(
                name='long_session_memory',
                passed=False,
                detail=f'round {round_index} did not complete: {outcome.status} {outcome.conclusion[:120]}',
                metrics={'rounds': rounds},
            )
        gc.collect()
        current, _peak = tracemalloc.get_traced_memory()
        traced_by_round.append(current)
        session_sizes.append(deep_size(session))

    gc.collect()
    rss_after_kb = _rss_kb()
    tracemalloc.stop()

    rss_ratio = (rss_after_kb / rss_before_kb) if rss_before_kb > 0 else 1.0
    steady_growth = traced_by_round[-1] - traced_by_round[9] if len(traced_by_round) >= 10 else 0
    session_size_r10 = session_sizes[9] if len(session_sizes) >= 10 else session_sizes[0]
    session_size_r20 = session_sizes[-1]
    session_steady_growth = session_size_r20 - session_size_r10
    history_messages = len(session.history)
    facts = session.memory.ledger.as_dict()
    recall_ok = state['recall_seen_fact'] and state['recall_answer_ok']
    bounded_history = history_messages <= session.memory.max_working_messages + 6
    memory_passed = (
        recall_ok
        and bounded_history
        and session_size_r20 <= SESSION_SIZE_CAP_BYTES
        and session_steady_growth <= SESSION_STEADY_GROWTH_LIMIT_BYTES
        and rss_ratio <= MEMORY_RSS_GROWTH_LIMIT
    )
    detail = (
        f'20-round recall={recall_ok} (fact injected={state["recall_seen_fact"]}); '
        f'working history={history_messages} messages (cap {session.memory.max_working_messages}); '
        f'session retained size r10={session_size_r10 / 1024:.1f} KiB r20={session_size_r20 / 1024:.1f} KiB '
        f'(steady growth {session_steady_growth / 1024:.1f} KiB); '
        f'RSS {rss_before_kb}->{rss_after_kb} KiB ratio={rss_ratio:.3f} (limit {MEMORY_RSS_GROWTH_LIMIT})'
    )
    return GateResult(
        name='long_session_memory',
        passed=memory_passed,
        detail=detail,
        metrics={
            'rounds': rounds,
            'recall_ok': recall_ok,
            'fact_injected_into_request': state['recall_seen_fact'],
            'working_history_messages': history_messages,
            'max_working_messages': session.memory.max_working_messages,
            'ledger_facts': facts,
            'folded_turns': session.memory.folded_turns,
            'steady_growth_bytes': steady_growth,
            'session_size_r10_bytes': session_size_r10,
            'session_size_r20_bytes': session_size_r20,
            'session_steady_growth_bytes': session_steady_growth,
            'rss_before_kb': rss_before_kb,
            'rss_after_kb': rss_after_kb,
            'rss_ratio': round(rss_ratio, 4),
            'rss_growth_limit': MEMORY_RSS_GROWTH_LIMIT,
        },
    )


async def run_all() -> FullReport:
    """Run the 300-case suite and both numeric gates and aggregate the report."""
    cases, category_stats = await run_contract_suite()
    overhead_gate = await run_overhead_gate()
    memory_gate = await run_memory_gate()
    gates = [overhead_gate, memory_gate]
    passed_cases = sum(1 for case in cases if case.passed)
    ok = passed_cases == len(cases) and all(gate.passed for gate in gates)
    return FullReport(
        ok=ok,
        total_cases=len(cases),
        passed_cases=passed_cases,
        failed_cases=len(cases) - passed_cases,
        category_stats=category_stats,
        cases=cases,
        gates=gates,
    )


def render_report(report: FullReport) -> str:
    """Render the human-readable Chinese acceptance report."""
    lines: list[str] = []
    lines.append('=' * 72)
    lines.append('客服智能助理契约验收报告 (customer-service contract)')
    lines.append('=' * 72)
    lines.append(f'300 场景: {report.passed_cases}/{report.total_cases} 通过, 失败 {report.failed_cases}')
    for key in sorted(report.category_stats):
        lines.append(f'  - {key}: {report.category_stats[key]}')
    for gate in report.gates:
        mark = 'PASS' if gate.passed else 'FAIL'
        lines.append(f'[{mark}] {gate.name}: {gate.detail}')
    failures = [case for case in report.cases if not case.passed]
    if failures:
        lines.append('-' * 72)
        lines.append(f'失败场景明细 ({len(failures)}):')
        for case in failures[:40]:
            lines.append(f'  {case.case_id} [{case.category}] {"; ".join(case.violations)[:300]}')
        if len(failures) > 40:
            lines.append(f'  ... 其余 {len(failures) - 40} 条见 JSON 报告')
    lines.append('-' * 72)
    lines.append('总体结论: ' + ('全部门禁通过 (ALL GATES PASS)' if report.ok else '存在未通过项 (FAILURES PRESENT)'))
    lines.append('=' * 72)
    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run all gates, print the report, optionally write JSON, and return the exit code."""
    parser = argparse.ArgumentParser(description='Run the customer-service 300-Q&A contract and performance gates.')
    parser.add_argument('--json', type=Path, default=REPORT_PATH, help='JSON report output path')
    parser.add_argument('--no-json', action='store_true', help='do not write a JSON report')
    args = parser.parse_args(argv)

    report = asyncio.run(run_all())
    print(render_report(report))
    if not args.no_json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report.to_json(), ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'JSON 报告已写入: {args.json}')
    return 0 if report.ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
