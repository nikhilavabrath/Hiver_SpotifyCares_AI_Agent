"""
Run after you've filled in human_quality_score in
eval/results/judge_validation_blind.csv (save it as
eval/results/judge_validation_scored.csv).

Prints and saves exact-match rate, within-1 match rate, and Pearson
correlation between the LLM judge's score and your independent score.
This is the evidence block for the report's eval-harness section.
"""
import argparse
import json
import sys
sys.path.insert(0, "eval")
import pandas as pd
from metrics import agreement_with_human


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", default="eval/results/judge_validation_scored.csv")
    ap.add_argument("--out", default="eval/results/judge_agreement.json")
    args = ap.parse_args()

    df = pd.read_csv(args.scored)
    df["human_quality_score"] = pd.to_numeric(df["human_quality_score"], errors="coerce")
    df["_judge_score_HIDDEN"] = pd.to_numeric(df["_judge_score_HIDDEN"], errors="coerce")

    n_missing = df["human_quality_score"].isna().sum()
    if n_missing:
        print(f"Warning: {n_missing} rows still missing human_quality_score, excluding them.")

    result = agreement_with_human(
        df["_judge_score_HIDDEN"].tolist(),
        df["human_quality_score"].tolist(),
        tolerance=1,
    )
    print(json.dumps(result, indent=2))
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
