from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import save_submission, train_and_predict, train_and_predict_with_tuning


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the baseline and export output.csv")
    parser.add_argument("--train-feature", required=True)
    parser.add_argument("--train-label", required=True)
    parser.add_argument("--test-feature", required=True)
    parser.add_argument("--output", default="output.csv")
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--tune-alpha", action="store_true", help="Select alpha on a day-level holdout split")
    args = parser.parse_args()

    if args.tune_alpha:
        submission, _, best_alpha, validation_score = train_and_predict_with_tuning(
            Path(args.train_feature),
            Path(args.train_label),
            Path(args.test_feature),
        )
        print(f"best_alpha={best_alpha} validation_score={validation_score}")
    else:
        submission, _ = train_and_predict(
            Path(args.train_feature),
            Path(args.train_label),
            Path(args.test_feature),
            alpha=args.alpha,
        )
    path = save_submission(submission, Path(args.output))
    print(path)


if __name__ == "__main__":
    main()
