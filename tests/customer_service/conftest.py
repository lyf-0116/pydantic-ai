"""Pytest bootstrap for the standalone ``customer_service`` application package.

The package lives at the repository root (it is an application, not part of the
``pydantic_ai`` library and not an installed workspace member), so add the repository root
to ``sys.path`` before the test modules import it.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
