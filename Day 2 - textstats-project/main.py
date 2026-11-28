"""Entry point:  python main.py FILE [-n 5] [--json] [--exclude-stopwords]"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from textstats.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
