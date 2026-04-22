from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .constants import EXPECTED_COLUMNS


@dataclass(frozen=True)
class SubmissionSpec:
    """Basic competition file constraints."""

    expected_columns: tuple[str, str, str] = EXPECTED_COLUMNS
    points_per_day: int = 96
    interval_minutes: int = 15


def validate_submission(df: pd.DataFrame) -> None:
    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    extras = [col for col in df.columns if col not in EXPECTED_COLUMNS]
    if extras:
        raise ValueError(f"Unexpected columns: {extras}")
    if len(df) % 96 != 0:
        raise ValueError("Submission row count must be a multiple of 96.")


def write_submission(df: pd.DataFrame, output_path: str | Path = "output.csv") -> Path:
    validate_submission(df)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path

