"""
Thin LLM client. Two modes, chosen automatically:

  - REAL mode: if ANTHROPIC_API_KEY is set in the environment, calls the real
    Claude API (model configurable, defaults to Haiku for cost).
  - MOCK mode: if no key is set, returns a deterministic, keyword-rule-based
    fake response so the *pipeline plumbing* can be built, run, and tested
    end-to-end before we spend a cent of real credit.

MOCK mode is clearly logged as such everywhere it's used (pipeline output
tags every record with "llm_mode": "mock"/"real") -- headline results must
never be reported from mock mode. This is enforced in eval/run_eval.py,
which refuses to compute headline metrics on mock-mode outputs.
"""
import os
import json
import re

def _extract_json(raw: str) -> dict:
    """
    Real models (especially open-weight ones via Groq) don't always return
    pure JSON even when told to -- markdown code fences, a stray leading
    sentence, or trailing commentary are common. Be liberal in what we
    accept: strip fences, then find the first {...} block if a direct parse
    fails, rather than treating any deviation as a hard failure.
    """
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    raise ValueError(f"Could not extract JSON from: {raw[:200]!r}")


MOCK_INTENT_RULES = [
    ("account_login", re.compile(r"\b(log ?in|sign ?up|password|username|can'?t access|account (locked|hacked))\b", re.I)),
    ("billing_subscription", re.compile(r"\b(cancel|subscription|premium|refund|charge(d)?|payment|student (discount|plan)|price)\b", re.I)),
    ("app_technical_bug", re.compile(r"\b(crash|crashing|won'?t (open|load|connect)|bug|freeze|error|not working|skip(s)?)\b", re.I)),
    ("content_catalog", re.compile(r"\b(album|artist|song|playlist|available|licens|catalog)\b", re.I)),
    ("gift_voucher", re.compile(r"\b(gift|voucher|e-?card|redeem|promo)\b", re.I)),
    ("positive_feedback", re.compile(r"\b(thank|thanks|love|best|great job|awesome|impressed)\b", re.I)),
]


def _mock_classify(text: str):
    for intent, pattern in MOCK_INTENT_RULES:
        if pattern.search(text):
            return intent, 0.6  # mock confidence, deliberately mediocre
    return "vague_unclear", 0.3


def _mock_draft(customer_text: str, retrieved: list):
    if retrieved:
        return f"[MOCK DRAFT] Hi! Thanks for reaching out. " \
               f"Based on similar past cases, here's a starting point: {retrieved[0]['brand_reply_text'][:120]}"
    return "[MOCK DRAFT] Hi! Thanks for reaching out, could you share a bit more detail so we can help?"


def _mock_judge(customer_text: str, draft: str, reference: str):
    # crude lexical overlap as a mock proxy score, 1-5
    overlap = len(set(draft.lower().split()) & set(reference.lower().split()))
    score = min(5, max(1, 1 + overlap // 3))
    return {"score": score, "reasoning": "[MOCK JUDGE] lexical-overlap proxy score, not a real quality judgment"}


class LLMClient:
    """
    Provider is chosen automatically from whichever API key is set, in this
    priority order: ANTHROPIC_API_KEY > GEMINI_API_KEY > GROQ_API_KEY > mock.
    Gemini is preferred over Groq when both are set: its free-tier token
    budget is far larger (hundreds of thousands of TPM vs Groq's 6000),
    which was the actual bottleneck we kept hitting on Groq.

    Force a specific provider with LLM_PROVIDER=anthropic|gemini|groq
    (e.g. to keep Anthropic credit for something else even if it's set).
    """

    ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"
    GEMINI_MODEL = "gemini-3.6-flash"
    GROQ_MODEL = "openai/gpt-oss-120b"

    def __init__(self, model: str = None):
        forced = os.environ.get("LLM_PROVIDER")
        anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
        gemini_key = os.environ.get("GEMINI_API_KEY")
        groq_key = os.environ.get("GROQ_API_KEY")

        key_by_provider = {"anthropic": anthropic_key, "gemini": gemini_key, "groq": groq_key}
        if forced in key_by_provider and key_by_provider[forced]:
            self.provider, self.api_key = forced, key_by_provider[forced]
        elif anthropic_key:
            self.provider, self.api_key = "anthropic", anthropic_key
        elif gemini_key:
            self.provider, self.api_key = "gemini", gemini_key
        elif groq_key:
            self.provider, self.api_key = "groq", groq_key
        else:
            self.provider, self.api_key = None, None

        self.mode = "real" if self.api_key else "mock"
        default_models = {"anthropic": self.ANTHROPIC_MODEL, "gemini": self.GEMINI_MODEL, "groq": self.GROQ_MODEL}
        self.model = model or default_models.get(self.provider)

    # Different providers are bound by different limits (Groq: tokens/min;
    # Gemini: requests/min, but a much bigger token budget). Track backoff
    # state per provider so one provider's degraded pace doesn't carry over
    # to another if you switch keys mid-project.
    BASE_INTERVAL = {"anthropic": 1.0, "gemini": 7.0, "groq": 3.0}
    MAX_SECONDS_BETWEEN_CALLS = 30.0
    MAX_RETRIES = 8

    _last_call_time = {}
    _current_interval = {}

    def _throttle(self):
        import time
        provider = self.provider
        LLMClient._current_interval.setdefault(provider, self.BASE_INTERVAL.get(provider, 3.0))
        last = LLMClient._last_call_time.get(provider, 0.0)
        elapsed = time.time() - last
        interval = LLMClient._current_interval[provider]
        if elapsed < interval:
            time.sleep(interval - elapsed)
        LLMClient._last_call_time[provider] = time.time()

    def _call_real(self, system: str, user: str, max_tokens: int = 300) -> str:
        import urllib.request
        import urllib.error
        import time
        import socket

        for attempt in range(self.MAX_RETRIES):
            self._throttle()
            try:
                return self._do_request(system, user, max_tokens)
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < self.MAX_RETRIES - 1:
                    provider = self.provider
                    current = LLMClient._current_interval.get(provider, self.BASE_INTERVAL.get(provider, 3.0))
                    LLMClient._current_interval[provider] = min(self.MAX_SECONDS_BETWEEN_CALLS, current * 1.6)
                    retry_after = e.headers.get("Retry-After")
                    wait = float(retry_after) if retry_after else LLMClient._current_interval[provider]
                    print(f"  [rate limited, backing off to {LLMClient._current_interval[provider]:.1f}s/call, "
                          f"waiting {wait:.0f}s...]")
                    time.sleep(wait)
                    continue
                elif e.code in (500, 502, 503, 504) and attempt < self.MAX_RETRIES - 1:
                    # Transient server-side error, not a rate limit -- short backoff, no
                    # need to permanently slow the whole run down for it.
                    wait = (attempt + 1) * 4
                    print(f"  [server error {e.code}, retrying in {wait}s...]")
                    time.sleep(wait)
                    continue
                raise
            except (urllib.error.URLError, ConnectionResetError, ConnectionAbortedError,
                    TimeoutError, socket.error) as e:
                if attempt < self.MAX_RETRIES - 1:
                    wait = (attempt + 1) * 3
                    print(f"  [connection error ({e}), retrying in {wait}s...]")
                    time.sleep(wait)
                    continue
                raise
        raise RuntimeError("Exceeded max retries.")

    def _do_request(self, system: str, user: str, max_tokens: int) -> str:
        import urllib.request
        if self.provider == "anthropic":
            body = json.dumps({
                "model": self.model,
                "max_tokens": max_tokens,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            }).encode()
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages",
                data=body,
                headers={
                    "content-type": "application/json",
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read())
            return "".join(b.get("text", "") for b in data.get("content", []))

        elif self.provider == "groq":
            # gpt-oss models are reasoning models: they spend completion tokens on
            # hidden chain-of-thought (in a separate "reasoning" field) BEFORE
            # writing the actual answer into "content". A small max_tokens budget
            # gets entirely consumed by reasoning, leaving content empty. Fix:
            # ask for low reasoning effort, and always allow enough tokens for
            # some reasoning + the actual answer.
            effective_max_tokens = max(max_tokens, 400)
            payload = {
                "model": self.model,
                "max_tokens": effective_max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
            if "gpt-oss" in self.model:
                payload["reasoning_effort"] = "low"
            body = json.dumps(payload).encode()
            req = urllib.request.Request(
                "https://api.groq.com/openai/v1/chat/completions",
                data=body,
                headers={
                    "content-type": "application/json",
                    "authorization": f"Bearer {self.api_key}",
                    "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                                  "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read())
            return data["choices"][0]["message"]["content"]

        elif self.provider == "gemini":
            # Gemini 3.x models think by default too (like Groq's gpt-oss), and
            # thinking tokens count against max_tokens. Docs recommend 2000+
            # when thinking is on -- our old 300 floor was starving content
            # here just like it did on Groq.
            body = json.dumps({
                "model": self.model,
                "max_tokens": max(max_tokens, 1000),
                "reasoning_effort": "low",
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }).encode()
            req = urllib.request.Request(
                "https://generativelanguage.googleapis.com/v1beta/chat/completions",
                data=body,
                headers={
                    "content-type": "application/json",
                    "authorization": f"Bearer {self.api_key}",
                    "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                                  "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read())
            return data["choices"][0]["message"]["content"]

        raise RuntimeError("No provider configured but _call_real was invoked -- this is a bug.")

    def classify_intent(self, customer_text: str, intents: list):
        if self.mode == "mock":
            intent, conf = _mock_classify(customer_text)
            return {"intent": intent, "confidence": conf, "llm_mode": "mock"}
        system = (
            "You classify a customer support tweet into exactly one intent label "
            f"from this list: {intents}. Respond with ONLY a JSON object: "
            '{"intent": "<label>", "confidence": <0-1 float>}. No other text.'
        )
        raw = self._call_real(system, customer_text, max_tokens=200)
        try:
            parsed = _extract_json(raw)
        except ValueError as e:
            print(f"  [WARN] classify_intent JSON parse failed: {e}")
            parsed = {"intent": "vague_unclear", "confidence": 0.0}
        parsed["llm_mode"] = f"real:{self.provider}"
        return parsed

    def draft_reply(self, customer_text: str, retrieved: list, brand: str = "Spotify"):
        if self.mode == "mock":
            return {"draft": _mock_draft(customer_text, retrieved), "llm_mode": "mock"}
        examples = "\n".join(
            f"- Past customer msg: {r['customer_text']}\n  Past {brand} reply: {r['brand_reply_text']}"
            for r in retrieved[:3]
        )
        system = (
            f"You are a support agent for {brand}, replying on Twitter. "
            f"Write a short (<280 char), on-brand reply to the customer's message below, "
            f"consistent with how {brand} has historically handled similar issues shown in the examples. "
            f"If the historical pattern is to ask the customer to DM account details, do the same rather than "
            f"inventing a resolution you cannot actually provide.\n\nHistorical examples:\n{examples}"
        )
        draft = self._call_real(system, customer_text, max_tokens=150)
        return {"draft": draft.strip(), "llm_mode": f"real:{self.provider}"}

    def judge_reply(self, customer_text: str, draft: str, reference: str):
        if self.mode == "mock":
            result = _mock_judge(customer_text, draft, reference)
            result["llm_mode"] = "mock"
            return result
        system = (
            "You are grading a draft customer-support reply for quality. "
            "Score 1-5 on: relevance to the customer's issue, factual consistency with the "
            "reference historical reply pattern, and tone. "
            'Respond with ONLY JSON: {"score": <1-5 int>, "reasoning": "<one sentence>"}.'
        )
        user = f"Customer message: {customer_text}\nDraft reply: {draft}\nReference historical reply: {reference}"
        raw = self._call_real(system, user, max_tokens=250)
        try:
            parsed = _extract_json(raw)
        except ValueError as e:
            print(f"  [WARN] judge_reply JSON parse failed: {e}")
            parsed = {"score": None, "reasoning": "parse_error"}
        parsed["llm_mode"] = f"real:{self.provider}"
        return parsed