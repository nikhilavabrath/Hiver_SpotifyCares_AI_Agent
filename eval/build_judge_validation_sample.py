"""
Build a sample for judge-vs-human agreement checking.

Takes eval/results/predictions.csv (produced by run_eval.py, which already
has a judge_score per row) and samples N rows across systems/score-buckets
for you to independently score 1-5 WITHOUT seeing the judge's score or
reasoning -- otherwise you'd anchor on it and the agreement number would be
fake. Writes a blind CSV (judge_score column removed) for you to fill in
`human_quality_score`. Run score_judge_agreement.py after.
"""
import argparse
import pandas as pd

N_TARGET = 40
SEED = 7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default="eval/results/predictions.csv")
    ap.add_argument("--out", default="eval/results/judge_validation_blind.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.predictions)
    df = df.dropna(subset=["judge_score"])

    # stratify roughly evenly across the judge's own score buckets 1-5, so the
    # agreement check isn't dominated by whatever score the judge gives most
    per_bucket = max(1, N_TARGET // 5)
    parts = []
    for score in sorted(df["judge_score"].unique()):
        sub = df[df["judge_score"] == score]
        n = min(len(sub), per_bucket)
        parts.append(sub.sample(n=n, random_state=SEED))
    sample = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)

    blind = sample[["golden_id", "system", "customer_text", "draft_reply"]].copy()
    blind["human_quality_score"] = ""  # 1-5, you fill this in blind
    blind["_judge_score_HIDDEN"] = sample["judge_score"]  # kept for later join, don't peek while scoring

    blind.to_csv(args.out, index=False)
    print(f"Wrote {len(blind)} rows to {args.out}")
    print("Score human_quality_score (1-5) without looking at the _judge_score_HIDDEN column.")


if __name__ == "__main__":
    main()
