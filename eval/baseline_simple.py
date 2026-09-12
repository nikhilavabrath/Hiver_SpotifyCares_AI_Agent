"""
Baseline 2: SIMPLE (no LLM, classic ML/IR).

  - Intent: TF-IDF + k-NN, trained on the full pairs corpus using the same
    keyword-rule pseudo-labels used to stratify the golden set. This is a
    real, non-trivial method -- just one that doesn't need an API call.
  - Draft reply: return the single most similar historical brand reply
    VERBATIM (no generation at all) -- the purest form of "grounded in
    history," with zero ability to adapt wording to the new message.
  - Escalation: single rule -- escalate if the nearest-neighbor similarity
    is below a fixed floor, auto-handle otherwise.

This is meant to isolate what the LLM actually buys us: if the simple
baseline scores close to the LLM agent, that's an important, honest finding
for the report -- not something to bury.
"""
import sys
sys.path.insert(0, "src")
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics.pairwise import cosine_similarity
from llm_client import _mock_classify

SIM_FLOOR = 0.12


class SimpleBaseline:
    def __init__(self, pairs_csv="data/processed/spotifycares_pairs.csv"):
        df = pd.read_csv(pairs_csv)
        df["customer_text"] = df["customer_text"].fillna("")
        df["brand_reply_text"] = df["brand_reply_text"].fillna("")
        df["pseudo_intent"] = df["customer_text"].apply(lambda t: _mock_classify(t)[0])

        self.df = df
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        self.X = self.vectorizer.fit_transform(df["customer_text"])

        self.knn = KNeighborsClassifier(n_neighbors=5)
        self.knn.fit(self.X, df["pseudo_intent"])

    def handle(self, customer_text: str):
        vec = self.vectorizer.transform([customer_text])
        intent = self.knn.predict(vec)[0]

        sims = cosine_similarity(vec, self.X)[0]
        best_idx = sims.argmax()
        best_sim = sims[best_idx]
        nn_reply = self.df.iloc[best_idx]["brand_reply_text"]

        action = "auto_handle" if best_sim >= SIM_FLOOR else "escalate"
        reason = (
            f"nearest-neighbor similarity {best_sim:.2f} >= floor {SIM_FLOOR}"
            if action == "auto_handle"
            else f"nearest-neighbor similarity {best_sim:.2f} below floor {SIM_FLOOR}"
        )

        return {
            "customer_text": customer_text,
            "intent": intent,
            "intent_confidence": None,
            "draft_reply": nn_reply,
            "action": action,
            "reason": reason,
            "top_retrieval_score": float(best_sim),
        }


if __name__ == "__main__":
    b = SimpleBaseline()
    for msg in ["my spotify keeps crashing on my phone", "how do i cancel premium"]:
        print(msg, "->", b.handle(msg))
