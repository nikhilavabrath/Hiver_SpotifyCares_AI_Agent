"""
Auto-handle vs escalate-to-human policy.

This is deliberately a set of explicit, readable rules -- not an LLM call --
because the assignment asks for a *decision with a stated reason*, and a rule
you can point to in a review is more trustworthy than "the model felt like it."
An LLM-based escalation layer is listed in "what I'd do with one more week."

Escalation triggers (any one is sufficient):
  1. Low classification confidence -> the agent doesn't know what it's dealing
     with, so it shouldn't act on it.
  2. Intent is inherently unsafe/sensitive for auto-handling (payments/refunds
     needing account-specific action, anything mentioning legal/safety terms).
  3. Vague/unclear intent -- no signal, no auto-action.
  4. Retrieval found no reasonably similar historical case (low top BM25 score)
     -- means we have nothing to ground the draft in.

Everything else is auto-handled with the LLM-drafted reply as a *suggested*
reply for a human to send (this is a support-agent-assist framing, not fully
autonomous sending -- see problem framing in the report).
"""

import re

CONFIDENCE_THRESHOLD = 0.55
RETRIEVAL_SCORE_FLOOR = 3.0

NEVER_AUTO_INTENTS = {
    "billing_subscription",  # touches money/refunds -- always wants a human check
}

# Word-boundary matching, not substring -- plain "in" checks false-trigger on
# short keywords embedded in unrelated words (e.g. "sue" inside "issues",
# which was caught in real eval data: a playback-issues complaint was wrongly
# escalated as a legal threat).
ALWAYS_ESCALATE_PATTERNS = [
    re.compile(r"\b" + re.escape(kw) + r"\b", re.I)
    for kw in ["lawyer", "legal", "sue", "fraud", "hacked", "stolen", "gdpr", "delete my data"]
]


def decide(intent: str, confidence: float, top_retrieval_score: float, customer_text: str):
    for pattern in ALWAYS_ESCALATE_PATTERNS:
        if pattern.search(customer_text):
            return {
                "action": "escalate",
                "reason": f"message contains sensitive keyword '{pattern.pattern}' -- always routed to a human regardless of intent/confidence",
            }

    if intent == "vague_unclear":
        return {"action": "escalate", "reason": "intent could not be determined from the message -- no signal to act on"}

    if confidence < CONFIDENCE_THRESHOLD:
        return {"action": "escalate", "reason": f"classification confidence {confidence:.2f} below threshold {CONFIDENCE_THRESHOLD}"}

    if intent in NEVER_AUTO_INTENTS:
        return {"action": "escalate", "reason": f"intent '{intent}' involves billing/account actions -- policy requires human review"}

    if top_retrieval_score < RETRIEVAL_SCORE_FLOOR:
        return {"action": "escalate", "reason": f"no sufficiently similar historical case found (top BM25 score {top_retrieval_score:.2f}) -- draft would be ungrounded"}

    return {"action": "auto_handle", "reason": f"intent '{intent}' classified with confidence {confidence:.2f}, grounded in similar historical cases"}