"""The full 300-Q&A contract plus the overhead and long-session memory gates."""

from __future__ import annotations

import pytest

from customer_service.benchmark import run_memory_gate, run_overhead_gate
from customer_service.scenarios import run_contract_suite

pytestmark = pytest.mark.moves_cache_prefix(
    reason='the contract harness scripts retries, cancellations and bounded-memory '
    'instruction updates across 300 independent turns'
)


async def test_all_300_contract_cases_pass() -> None:
    cases, _category_stats = await run_contract_suite()
    assert len(cases) == 300
    failures = [case for case in cases if not case.passed]
    if failures:
        details = [f'{case.case_id}: {"; ".join(case.violations)}' for case in failures[:10]]
        pytest.fail('contract failures:\n' + '\n'.join(details))


async def test_overhead_gate() -> None:
    gate = await run_overhead_gate()
    assert gate.passed, gate.detail
    assert gate.metrics['median_ms'] <= 20.0
    assert gate.metrics['p95_ms'] <= 35.0


async def test_long_session_memory_gate() -> None:
    gate = await run_memory_gate()
    assert gate.passed, gate.detail
    assert gate.metrics['recall_ok'] is True
    assert gate.metrics['rss_ratio'] <= 1.15
