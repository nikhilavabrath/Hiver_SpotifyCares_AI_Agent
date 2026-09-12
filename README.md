# Hiver SDE Intern Take-Home — SpotifyCares AI Support Agent

An AI support agent for **@SpotifyCares**, built from the Kaggle "Customer
Support on Twitter" dataset: intent classification, retrieval-grounded reply
drafting, and an auto-handle vs. escalate decision with a stated reason.

## Why SpotifyCares

Considered AmazonHelp and Uber_Support too (see decision log). Picked
SpotifyCares for a single, bounded product surface — one brand's support
patterns are learnable and explainable in the time available, versus Amazon's
sprawl across shipping/refunds/fraud/etc.

## Repo layout

```
data/
  raw/twcs/twcs.csv          # full Kaggle dataset (you provide this locally)
  processed/spotifycares_pairs.csv   # ingested customer<->brand reply pairs (included)
  golden_eval/
    golden_unlabeled.csv     # 217 stratified candidates for hand-labeling
    golden_labeled.csv       # your labeled golden set (you produce this)
src/
  ingest.py       # rebuilds processed/spotifycares_pairs.csv from raw twcs.csv
  retrieval.py    # BM25 grounding index over historical replies
  llm_client.py   # Claude (Anthropic) or Llama (Groq, free) API wrapper + mock mode
  escalate.py     # auto-handle vs escalate rules, with stated reasons
  pipeline.py     # full agent: classify -> retrieve -> draft -> escalate decision
eval/
  sample_golden_set.py           # (already run) built golden_unlabeled.csv
  baseline_trivial.py            # baseline 1: majority intent, always auto-handle
  baseline_simple.py             # baseline 2: TF-IDF+kNN, no LLM at all
  metrics.py                     # intent accuracy, action precision/recall, judge agreement
  run_eval.py                    # MAIN HARNESS -- run this
  build_judge_validation_sample.py  # blind sample for judge-vs-human agreement check
  score_judge_agreement.py          # computes that agreement
golden_labeling_tool.html    # standalone browser tool for hand-labeling the golden set
reports/                     # report + decision log go here (in progress)
```

## Quickstart (reproduce in under 15 minutes)

1. `pip install -r requirements.txt`
2. Get a free API key (no credit card): https://console.groq.com/keys
   (or use a paid Anthropic key at https://platform.claude.com if you have one)
3. `export GROQ_API_KEY=your_key_here` (or `export ANTHROPIC_API_KEY=...`)
4. **Label the golden set**, if not already done: open `golden_labeling_tool.html`
   in a browser, label 150+ examples, click "Download labeled CSV", save it as
   `data/golden_eval/golden_labeled.csv`.
5. Run the harness:
   ```
   python3 eval/run_eval.py --golden data/golden_eval/golden_labeled.csv
   ```
6. (Required deliverable) Judge validation:
   ```
   python3 eval/build_judge_validation_sample.py
   # fill in human_quality_score in eval/results/judge_validation_blind.csv,
   # WITHOUT looking at the hidden judge-score column, then save as:
   # eval/results/judge_validation_scored.csv
   python3 eval/score_judge_agreement.py
   ```
7. Results: `eval/results/summary.json`, `eval/results/predictions.csv` (for
   failure analysis), `eval/results/judge_agreement.json`.

### If you don't have `data/raw/twcs/twcs.csv` locally

You don't need it to run the eval — `data/processed/spotifycares_pairs.csv`
(already built) has everything the pipeline needs. You'd only re-run
`src/ingest.py` if you wanted to rebuild that file from scratch or try a
different brand.

## Try a single message manually

```
python3 src/pipeline.py "my spotify keeps crashing on my phone"
```

## Mock mode

If no API key is set, everything still runs — `llm_client.py` falls back to a
deterministic mock (keyword rules for classification, template drafts). This
is for testing the pipeline plumbing only. `run_eval.py` will refuse to treat
mock-mode output as a real result (`headline_reportable: false` in the
summary) — don't quote mock numbers in the report.
