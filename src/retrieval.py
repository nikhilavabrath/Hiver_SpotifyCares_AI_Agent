"""
Retrieval over historical (customer_text -> brand_reply_text) pairs.

Why BM25 over embeddings: for short, noisy tweet-length text, lexical overlap
(BM25) is a strong, cheap, fully-explainable baseline retriever. It also means
"grounding" doesn't secretly depend on an embedding model we'd have to justify
separately. This is a documented simplification, not an oversight -- see
decision log.

Retrieval unit = customer_text (the query side). We return the matched
historical pairs (customer_text, brand_reply_text) so the drafter can see how
similar past complaints were actually handled.
"""
import re
import pandas as pd
from rank_bm25 import BM25Okapi


TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokenize(text: str):
    return TOKEN_RE.findall(str(text).lower())


class HistoricalReplyIndex:
    def __init__(self, pairs_csv: str):
        self.df = pd.read_csv(pairs_csv)
        self.df["customer_text"] = self.df["customer_text"].fillna("")
        self.df["brand_reply_text"] = self.df["brand_reply_text"].fillna("")
        self.corpus_tokens = [tokenize(t) for t in self.df["customer_text"]]
        self.bm25 = BM25Okapi(self.corpus_tokens)

    def search(self, query: str, k: int = 5, exclude_customer_tweet_id=None):
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
        results = []
        for i in ranked:
            row = self.df.iloc[i]
            if exclude_customer_tweet_id is not None and row["customer_tweet_id"] == exclude_customer_tweet_id:
                continue
            if scores[i] <= 0:
                break
            results.append({
                "score": float(scores[i]),
                "customer_text": row["customer_text"],
                "brand_reply_text": row["brand_reply_text"],
                "resolved_heuristic": bool(row["resolved_heuristic"]),
            })
            if len(results) >= k:
                break
        return results


if __name__ == "__main__":
    idx = HistoricalReplyIndex("data/processed/spotifycares_pairs.csv")
    for r in idx.search("my spotify keeps crashing on my phone", k=3):
        print(round(r["score"], 2), "|", r["customer_text"][:80], "->", r["brand_reply_text"][:80])
