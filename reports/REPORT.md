# Report — SpotifyCares AI Support Agent

## 1. Problem framing

**What "good" means for this brand.** SpotifyCares handles a single digital
product's support load on Twitter — no physical safety complaints, no
shipping/fraud sprawl. "Good" here means: (1) correctly bucket a customer
complaint into one of a small number of real intents, (2) draft a reply
consistent with how SpotifyCares has *actually* replied to similar issues
historically, not a generically plausible-sounding one, and (3) know when
**not** to act — escalating ambiguous, high-stakes, or under-grounded cases
to a human rather than guessing.

**What we chose not to build.** This agent produces a *suggested* reply for
human review, not a fully autonomous auto-send system — billing/subscription
intents and any message containing safety/legal/fraud language are always
routed to a human regardless of model confidence (see `src/escalate.py`).
We also chose not to build a vector-embedding retrieval layer; BM25 lexical
retrieval was sufficient for tweet-length text and avoids an unexplainable
embedding-model dependency. We did not attempt multi-language support or
fine-tuning — out of scope for the timeline.

**A structural limitation of the data itself, discovered early:** we
quantified how many SpotifyCares replies are just "please DM us" deflections
rather than public resolutions — **32.5% of all replies**, and **41.7% of
replies our "resolved" heuristic flags as resolved** are actually just DM
deflections. The real resolution, for a large share of cases, happens in a
private DM we structurally cannot see. This means "grounded in how the
brand has historically resolved similar issues" has to honestly include
"the historical pattern is often to ask for DM, not resolve publicly" — for
account/billing/PII-adjacent intents, reproducing that deflection pattern
*is* the correct grounded behavior, not a failure of the system.

## 2. Results vs. baselines

All real (non-mock, `llm_mode: real:groq`) numbers below come from a
**40-row stratified subsample** of our 171-row hand-labeled golden set —
see Section 4 for why the sample is smaller than the full golden set.

| System | Intent accuracy | Escalate F1 | Unsafe auto-handle rate | Judge quality (1-5) |
|---|---|---|---|---|
| **LLM agent** | **0.70** | **0.52** | 0.20 | 4.93 |
| Baseline: trivial (majority-class, always auto-handle) | 0.00 | 0.00 | 0.40 | 1.87 |
| Baseline: simple (TF-IDF+kNN, verbatim nearest-neighbor reply) | 0.40 | 0.00 | 0.40 | 4.60 |

The LLM agent clearly beats both baselines on the metrics that matter most:
it more than doubles the simple baseline's intent accuracy, and unlike
either baseline it actually escalates when it should (F1 = 0.52 vs. 0.00
for both baselines, which never correctly escalate a case that needed it).

## 3. Failure analysis — top failure modes, with real examples

**1. Confidence-based escalation misses genuinely complex cases.**
Example: a customer describing a multi-step Facebook-account-linking login
problem was classified `account_login` with 93% confidence and auto-handled
— but a human labeler correctly flagged this as needing escalation. High
model confidence on the *intent* doesn't mean the *situation* is simple.
Hypothesis: confidence reflects "how sure am I this is a login issue," not
"how safe is it to let this be auto-handled" — these are different
questions our current policy conflates.

**2. Geography/identity-adjacent account issues slip through.**
Example: "app says I am abroad, can't log in" was classified with 97%
confidence and auto-handled, but human judgment said escalate — this kind
of account-lockout case often needs identity verification a template reply
can't provide. Currently only `billing_subscription` is in our
`NEVER_AUTO_INTENTS` policy; `account_login` arguably should be too, at
least for lockout/access-recovery sub-cases.

**3. A real code bug: substring keyword matching false-triggers.**
A message about "playback **iss**u**e**s" was escalated as a legal threat
because our original keyword check did plain substring matching, and
`"sue"` is a substring of `"issues"`. Found from real eval data, fixed with
word-boundary regex matching. Left in the report because it's a good
illustration of why testing against *real* messages (not synthetic
examples) matters — this would never have surfaced from hand-written test
cases.

**4. The LLM judge shows a ceiling effect — partially explained, not fully
a flaw.**
Judge scores for the LLM agent (4.93/5) and even the simple baseline's
verbatim-copied historical replies (4.60/5) cluster near the maximum, while
only the trivial baseline's generic reply scores meaningfully lower (1.87).
This looked like a possible calibration problem, so we ran the required
judge-vs-human agreement check: on 26 blind-scored rows, **Pearson
r = 0.91** and **100% of judge scores were within 1 point of the human
score** (exact match: 46%). That's strong agreement — it suggests the
near-ceiling scores mostly reflect genuinely good, well-grounded replies
rather than a judge that can't discriminate. The one real caveat: 46%
exact-match means the judge and a human rarely land on the *identical*
number, which is normal on a 1-5 scale (two human raters often disagree by
one point too) but means the score shouldn't be read with more precision
than "within about a point."

**5. Region/gift-card-specific billing edge cases aren't covered by the
escalation policy.**
A gift-card region-restriction complaint was auto-handled at 97%
confidence, but a human said escalate. `gift_voucher` isn't in
`NEVER_AUTO_INTENTS`, but region-specific exceptions are exactly the kind
of case where a wrong autonomous answer (implying an exception exists when
it doesn't) is worse than a generic "we'll DM you."

## 4. What's misleading about my headline number

Several things, stated plainly rather than left for someone else to find:

- **Sample size.** The real (non-mock) results above come from a 40-row
  subsample, not the full 171-row golden set. This was a live engineering
  constraint, not a choice for convenience — three different free-tier LLM
  providers (Anthropic paywall with no free trial-without-card, Groq's
  token-per-minute limits then sustained account-level throttling after
  heavy testing, Gemini's undocumented 20-requests/day cap on a preview
  model) each blocked a full run within the project timeline. 40 rows is
  enough to show direction, not enough to trust the second decimal place.
- **The trivial baseline's 0.00 accuracy is partly an artifact of our own
  sampling choice**, not purely a sign of how bad majority-vote is in the
  wild. The golden set is deliberately stratified evenly across all 7
  intents (for labeling diversity), not representative of true corpus
  frequency — so a majority-vote baseline looks far worse here than it
  would against real, naturally-distributed traffic.
- **The judge's near-ceiling scores (Section 3, failure mode 4) were checked
  against human judgment, not left as an assumption.** 26 rows blind-scored
  independently: Pearson r = 0.91, 100% within one point of the human score.
  This is genuinely reassuring, but it's still only 26 rows — not enough to
  rule out the judge missing more subtle quality differences a larger
  agreement sample might reveal.
- **"Resolved" is not observable from public data** (Section 1) — no
  metric in this report claims to measure whether a customer's problem was
  actually fixed, only whether the agent's classification/reply/escalation
  decision matched a human labeler's judgment of what *should* happen.

## 5. What I'd do with one more week

1. Get a full, real 171-row eval run (not just 40) — either by paying for
   Anthropic API access, or spacing Groq calls across multiple days to
   respect free-tier limits without triggering sustained throttling.
2. Expand the judge-vs-human agreement check beyond 26 rows to increase
   confidence in the r = 0.91 finding, and specifically test whether the
   judge can discriminate between two *good-but-different-quality* replies
   (our current sample mostly contrasts obviously-bad vs. good, which is an
   easier discrimination task than telling good apart from great).
3. Tighten the escalation policy based on failure modes 1-2-5 above:
   move `account_login` (or at least its access-recovery sub-cases) and
   `gift_voucher` region-exception cases into stricter human-review rules.
4. Get a second human labeler on a subset of the golden set to compute
   real inter-annotator agreement — right now "ground truth" is one
   person's judgment (mine), which is itself a limitation worth stating.
5. Test retrieval quality more rigorously — right now we assume BM25's
   top match is "similar enough to ground on," but haven't measured this
   directly against human judgment of similarity.
