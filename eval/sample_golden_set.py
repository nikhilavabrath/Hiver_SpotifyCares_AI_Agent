"""
Sample candidates for the golden evaluation set.

Sampling strategy (documented here + in the report's "how we sampled" note):
  - Stratify by the MOCK classifier's predicted intent bucket, so the golden
    set isn't accidentally 80% "app crashed" just because that's the most
    common complaint. Rare intents (gift_voucher, positive_feedback) are
    deliberately over-sampled relative to their true frequency so the eval
    set can actually say something about them.
  - Within each bucket, sample randomly (fixed seed) rather than cherry-pick,
    so we're not unconsciously selecting "easy" examples.
  - Drop near-duplicate customer_text (exact string match after lowercasing)
    to avoid the golden set being inflated by copy-paste complaints.
  - Target ~220 total so after dropping any unusable rows during labeling
    (e.g. non-English, spam) we still clear the 150-250 requirement.

This produces an UNLABELED file with an empty human_intent / human_action /
human_notes column for you to fill in by hand. The mock classifier's guess is
included as `model_suggested_intent` for reference ONLY -- label based on
your own read of the customer_text, not the suggestion, or the eval becomes
circular (grading the model against its own guesses).
"""
import sys
sys.path.insert(0, "src")
import pandas as pd
from llm_client import _mock_classify

N_TARGET = 220
SEED = 42

def main():
    df = pd.read_csv("data/processed/spotifycares_pairs.csv")
    df["customer_text"] = df["customer_text"].fillna("")
    df["_text_lower"] = df["customer_text"].str.lower()
    df = df.drop_duplicates(subset="_text_lower").drop(columns="_text_lower")
    df = df[df["customer_text"].str.len() > 5]

    df["model_suggested_intent"] = df["customer_text"].apply(lambda t: _mock_classify(t)[0])

    buckets = df["model_suggested_intent"].unique().tolist()
    per_bucket = max(1, N_TARGET // len(buckets))

    sampled_parts = []
    for b in buckets:
        sub = df[df["model_suggested_intent"] == b]
        n = min(len(sub), per_bucket)
        sampled_parts.append(sub.sample(n=n, random_state=SEED))
    sampled = pd.concat(sampled_parts).sample(frac=1, random_state=SEED).reset_index(drop=True)

    out = sampled[[
        "customer_tweet_id", "customer_text", "prior_context",
        "brand_reply_text", "model_suggested_intent",
    ]].copy()
    out.insert(0, "golden_id", [f"g{i:04d}" for i in range(len(out))])
    out["human_intent"] = ""
    out["human_action"] = ""   # auto_handle / escalate
    out["human_action_reason"] = ""
    out["notes"] = ""

    out_path = "data/golden_eval/golden_unlabeled.csv"
    out.to_csv(out_path, index=False)
    print(f"Wrote {len(out)} candidates to {out_path}")
    print(out["model_suggested_intent"].value_counts())

if __name__ == "__main__":
    main()
