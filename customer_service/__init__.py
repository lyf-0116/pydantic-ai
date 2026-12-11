"""Customer-service assistant reference solution built on Pydantic AI.

The package is a self-contained, offline-verifiable answer to the production incidents
described in the task: step-local tool-argument retries, same-turn tool result chaining,
cancellation that stops all downstream calls and cost, bounded long-session memory, explicit
retry-exhaustion conclusions and a tight per-turn overhead budget.

Run the full contract, overhead and memory gates with::

    python -m customer_service.benchmark

or the pytest suite with::

    uv run pytest tests/customer_service -q
"""

from __future__ import annotations

import os as _os

# Keep the framework's promotional banner and update check out of deterministic benchmark
# output. This must run before pydantic_ai is imported by the submodules below.
_os.environ.setdefault('PYDANTIC_AI_NO_BANNER', '1')
_os.environ.setdefault('PYDANTIC_AI_NO_VERSION_CHECK', '1')

from .assistant import CustomerServiceAssistant, TurnOutcome, build_assistant
from .deps import CustomerSession
from .schemas import AssistantAnswer

__all__ = [
    'AssistantAnswer',
    'CustomerServiceAssistant',
    'CustomerSession',
    'TurnOutcome',
    'build_assistant',
]

__version__ = '1.0.0'
