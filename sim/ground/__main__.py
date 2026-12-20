"""python -m ground ...  or  python ground ..."""
import sys
from pathlib import Path

if not __package__:                       # started as `python ground`: make the package importable
    sys.path[0] = str(Path(__file__).resolve().parents[1])

from ground.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
