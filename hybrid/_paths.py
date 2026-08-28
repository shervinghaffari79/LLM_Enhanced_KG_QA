"""One-line path shim: Agentic_Memory/thesis_eval uses package-absolute imports
(`from memory.cylinders import ...`), so its root must be on sys.path before
any `memory.*` import. Kept in its own module so importing `hybrid` is enough.
"""

import sys
from pathlib import Path

_THESIS_EVAL = Path(__file__).resolve().parent.parent / "Agentic_Memory" / "thesis_eval"
if str(_THESIS_EVAL) not in sys.path:
    sys.path.append(str(_THESIS_EVAL))  # append (not insert) so the project root wins name clashes
