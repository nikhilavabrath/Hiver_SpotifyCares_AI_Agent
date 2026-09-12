"""
Ingest the Customer Support on Twitter dataset (twcs.csv) and reconstruct
customer -> brand reply pairs for a single brand, with prior thread context.

Why pairs, not raw tweets:
  - A customer tweet in isolation is often under-specified ("still broken?!").
    The classifier/drafter needs the customer's *original* complaint tweet,
    plus any earlier turns in the same thread, to have enough signal.
  - The brand's reply is the "how this brand historically resolved this" data
    our retrieval step grounds on later.

Output: data/processed/<brand>_pairs.csv with columns:
  thread_id, customer_tweet_id, customer_text, customer_created_at,
  prior_context (customer's earlier tweets in this thread, oldest->newest),
  brand_reply_id, brand_reply_text, brand_reply_created_at,
  resolved (heuristic: True if this was the last brand reply in the thread
             AND no further customer tweet followed within the captured window)
"""
import argparse
import pandas as pd


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        dtype=str,
        parse_dates=["created_at"],
        date_format="%a %b %d %H:%M:%S %z %Y",
    )
    df["response_tweet_id"] = df["response_tweet_id"].fillna("")
    df["in_response_to_tweet_id"] = df["in_response_to_tweet_id"].fillna("")
    return df


def build_pairs(df: pd.DataFrame, brand: str) -> pd.DataFrame:
    by_id = df.set_index("tweet_id", drop=False)

    brand_replies = df[(df["author_id"] == brand) & (df["inbound"] == "False")].copy()

    def get_context(customer_tweet_id, max_hops=4):
        """Walk backwards through in_response_to chain to gather prior customer turns."""
        chain = []
        cur = customer_tweet_id
        hops = 0
        while cur and cur in by_id.index and hops < max_hops:
            row = by_id.loc[cur]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            if row["inbound"] != "True":
                break
            chain.append(row["text"])
            cur = row["in_response_to_tweet_id"]
            hops += 1
        return list(reversed(chain[1:]))  # exclude the tweet itself, oldest first

    records = []
    for _, reply in brand_replies.iterrows():
        cust_id = reply["in_response_to_tweet_id"]
        if not cust_id or cust_id not in by_id.index:
            continue
        cust_row = by_id.loc[cust_id]
        if isinstance(cust_row, pd.DataFrame):
            cust_row = cust_row.iloc[0]
        if cust_row["inbound"] != "True":
            continue

        prior_context = get_context(cust_id)

        # heuristic "resolved": brand's reply has no further customer response chained to it
        resp_ids = [r for r in reply["response_tweet_id"].split(",") if r]
        further_customer_reply = any(
            r in by_id.index and by_id.loc[r]["inbound"] == "True" for r in resp_ids
        ) if resp_ids else False

        records.append({
            "thread_id": cust_row["tweet_id"],
            "customer_tweet_id": cust_row["tweet_id"],
            "customer_text": cust_row["text"],
            "customer_created_at": cust_row["created_at"],
            "prior_context": " || ".join(prior_context) if prior_context else "",
            "brand_reply_id": reply["tweet_id"],
            "brand_reply_text": reply["text"],
            "brand_reply_created_at": reply["created_at"],
            "resolved_heuristic": not further_customer_reply,
        })

    out = pd.DataFrame(records)
    out = out.drop_duplicates(subset=["customer_tweet_id"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/twcs/twcs.csv")
    ap.add_argument("--brand", default="SpotifyCares")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out_path = args.out or f"data/processed/{args.brand.lower()}_pairs.csv"

    print(f"Loading {args.raw} ...")
    df = load_raw(args.raw)
    print(f"Loaded {len(df):,} rows")

    pairs = build_pairs(df, args.brand)
    print(f"Built {len(pairs):,} customer->{args.brand} reply pairs")
    pairs.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
