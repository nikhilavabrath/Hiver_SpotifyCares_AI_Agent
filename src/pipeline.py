"""
End-to-end pipeline for a single incoming customer message:
  1. classify intent
  2. retrieve similar historical (customer, brand reply) pairs
  3. draft a grounded reply
  4. decide auto-handle vs escalate, with a reason

Run as a library (see eval/run_eval.py) or standalone for a quick manual check:
  python3 src/pipeline.py "my spotify keeps crashing on my phone"
"""
import sys
from retrieval import HistoricalReplyIndex
from llm_client import LLMClient
from escalate import decide

INTENTS = [
    "account_login",
    "billing_subscription",
    "app_technical_bug",
    "content_catalog",
    "gift_voucher",
    "positive_feedback",
    "vague_unclear",
]


class SupportAgent:
    def __init__(self, pairs_csv="data/processed/spotifycares_pairs.csv", brand="Spotify"):
        self.index = HistoricalReplyIndex(pairs_csv)
        self.llm = LLMClient()
        self.brand = brand

    def handle(self, customer_text: str, customer_tweet_id=None):
        retrieved = self.index.search(customer_text, k=5, exclude_customer_tweet_id=customer_tweet_id)
        top_score = retrieved[0]["score"] if retrieved else 0.0

        cls = self.llm.classify_intent(customer_text, INTENTS)
        draft = self.llm.draft_reply(customer_text, retrieved, brand=self.brand)
        decision = decide(cls["intent"], cls.get("confidence", 0.0), top_score, customer_text)

        return {
            "customer_text": customer_text,
            "intent": cls["intent"],
            "intent_confidence": cls.get("confidence"),
            "draft_reply": draft["draft"],
            "action": decision["action"],
            "reason": decision["reason"],
            "top_retrieval_score": top_score,
            "retrieved_examples": retrieved[:3],
            "llm_mode": cls.get("llm_mode", "unknown"),
        }


if __name__ == "__main__":
    agent = SupportAgent()
    text = sys.argv[1] if len(sys.argv) > 1 else "my spotify keeps crashing on my phone"
    result = agent.handle(text)
    for k, v in result.items():
        if k == "retrieved_examples":
            continue
        print(f"{k}: {v}")
