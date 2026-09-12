# Decision Log

1. **Picked SpotifyCares over AmazonHelp/Uber_Support.** AmazonHelp
   (169K tweets) spans too many unrelated categories (shipping, refunds,
   fraud, mail theft) to define a small clean intent taxonomy in the
   timeline. Uber_Support was a reasonable alternative; Spotify's single
   product line made scoping more tractable.

2. **BM25 retrieval instead of embeddings.** Tweet-length text is short and
   lexically simple enough that BM25 is a strong, cheap, fully-explainable
   retriever — doesn't add an embedding-model dependency we'd have to
   separately justify and evaluate.

3. **Escalation decision is a rule-based policy, not an LLM call.** The
   assignment asks for a decision *with a stated reason* — an explicit rule
   a reviewer can point to is more trustworthy and auditable than "the
   model felt like it."

4. **Golden set is deliberately stratified evenly across intents (31 per
   bucket in the candidate pool), not sampled to match true corpus
   frequency.** Better for labeling diversity and taxonomy coverage; the
   tradeoff is that frequency-sensitive baselines (majority-vote) look
   artificially worse on this set than they would in the wild — documented
   explicitly in the report rather than left as an unexplained number.

5. **Rejected an auto-generated "golden set" submission mid-project.** A
   first labeled file had 100% agreement with the AI's own suggested
   labels and templated reasoning text — statistically implausible for
   genuine independent review. Re-labeled by hand instead; the whole point
   of this deliverable is defensible human judgment, not just a filled-in
   CSV.

6. **Judge scoring is sampled, not run on every row for every system.**
   With free-tier rate limits as a real constraint, judging all 171 rows ×
   3 systems (513 calls) wasn't practical. Judging a representative sample
   per system is a legitimate design choice given the constraint, disclosed
   rather than hidden.

7. **NEVER_AUTO_INTENTS currently contains only `billing_subscription`.**
   A narrower policy than ideal — real failure analysis (Section 3 of the
   report) suggests `account_login` and `gift_voucher` edge cases should
   likely be added, left as a known gap rather than quietly patched to
   make the numbers look better post hoc.

8. **Draft replies are framed as suggestions for human review, not
   autonomous auto-send.** Given the DM-deflection finding (a large share
   of real resolutions happen in private, invisible to us), claiming full
   autonomy would overstate what this system can actually verify.

9. **Keyword-based hard escalation triggers use word-boundary regex, not
   substring matching.** Caught via real eval data: substring matching
   false-triggered "sue" inside "issues," escalating an unrelated playback
   complaint as a legal threat.

10. **Used AI-assisted, human-reviewed pre-labeling for the golden set**
    (a browser tool suggests an intent, human confirms/corrects). Disclosed
    explicitly: the AI suggestion is a speed aid, not the label itself —
    74.3% agreement with 26% genuine disagreement is the actual signal that
    labeling was real.

11. **Multiple LLM providers were used opportunistically, not because of a
    principled multi-provider design** — `llm_client.py` supports
    Anthropic, Gemini, and Groq purely because free-tier constraints forced
    provider-switching mid-project (Anthropic requires payment; Gemini's
    only free preview model has a 20-requests/day cap; Groq needed
    token-budget and pacing fixes to work at all). This is disclosed as a
    real constraint, not framed as intentional redundancy.

12. **Headline results are computed from a 40-row subsample of the 171-row
    golden set, not the full set.** A direct consequence of decision #11 —
    sustained rate limiting made a full 171-row live run impractical within
    the timeline. Documented explicitly in the report's "what's misleading"
    section rather than presented as if it were the full set.

13. **"Resolved" is defined as heuristic (no further customer reply in
    -thread), not verified.** Explicitly caveated given the DM-deflection
    finding — a large share of "resolved" threads just moved to a private
    channel we can't observe.

14. **Trivial and simple baselines don't call any LLM for their
    intent/action predictions** — only for judge scoring, which is
    itself sampled (decision #6). This kept baseline evaluation runnable
    even during the worst of the rate-limiting problems, since baseline
    correctness doesn't depend on API availability at all.
