"""
Baseline 1: TRIVIAL.

The dumbest thing that could possibly "work": always predict the single most
common intent in the training data, and always auto-handle (never escalate).

This exists purely so the headline number has a floor to beat. If our agent
doesn't clear this by a wide margin, nothing else about the project matters.
"""
import pandas as pd


class TrivialBaseline:
    def __init__(self, pairs_csv="data/processed/spotifycares_pairs.csv"):
        # majority intent, computed via the same mock rules used to build the
        # golden set strata (see llm_client._mock_classify) applied to the
        # full pair corpus, not just the stratified golden sample
        import sys
        sys.path.insert(0, "src")
        from llm_client import _mock_classify
        df = pd.read_csv(pairs_csv)
        df["customer_text"] = df["customer_text"].fillna("")
        intents = df["customer_text"].apply(lambda t: _mock_classify(t)[0])
        self.majority_intent = intents.value_counts().idxmax()

    def handle(self, customer_text: str):
        return {
            "customer_text": customer_text,
            "intent": self.majority_intent,
            "intent_confidence": 1.0,
            "draft_reply": "Hi! Thanks for reaching out, we'll take a look and get back to you.",
            "action": "auto_handle",
            "reason": "trivial baseline: always auto-handles",
        }


if __name__ == "__main__":
    b = TrivialBaseline()
    print("majority intent:", b.majority_intent)
