from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ai4s_storage_bidding.submission import make_empty_template, write_submission


def main() -> None:
    output = Path("submissions/output_template.csv")
    write_submission(make_empty_template(), output)
    print(output)


if __name__ == "__main__":
    main()
