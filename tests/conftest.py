"""Make the shared fixtures importable from every test folder."""

import sys
from pathlib import Path

for folder in (Path(__file__).parent, Path(__file__).parent / "strands"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
