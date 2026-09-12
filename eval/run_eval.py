"""
Main evaluation harness.

Usage:
    python3 eval/run_eval.py --golden data/golden_eval/golden_labeled.csv

What it does:
  1. Loads only the ROWS THAT HAVE A HUMAN LABEL (human_intent + human_action
     both non-empty). Prints how many that is, and refuses to run if it's
     fewer than 20 -- too few for any metric to mean anything.
  2. Runs three systems on every labeled row: the LLM agent (src/pipeline.py),
     the trivial baseline, and the simple (no-LLM) baseline.
  3. Computes: intent accuracy + per-class F1, escalate-decision precision/
     recall/F1 (escalate framed as the positive class -- see metrics.py for
     why), and LLM-judge reply-quality scores.
  4. Writes a per-row predictions CSV (for failure analysis) and a summary
     JSON (for the report) to eval/results/.

MOCK MODE GUARDRAIL: if the LLM agent or judge ran in mock mode (no
ANTHROPIC_API_KEY set), the summary is written but stamped
"headline_reportable": false and a loud warning is printed. Mock-mode numbers
must never be quoted as real results -- they only prove the harness works.
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, "src")
sys.path.insert(0, "eval")

import pandas as pd
from pipeline import SupportAgent
from baseline_trivial import TrivialBaseline
from baseline_simple import SimpleBaseline
from llm_client import LLMClient
from metrics import intent_accuracy, per_class_report, action_confusion, judge_score_summary

MIN_LABELED_ROWS = 20


def load_labeled_golden(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["human_intent"] = df["human_intent"].fillna("")
    df["human_action"] = df["human_action"].fillna("")
    labeled = df[(df["human_intent"] != "") & (df["human_action"] != "")].copy()
    return labeled


def run_system(name: str, handler_fn, rows: pd.DataFrame, judge: LLMClient, judge_sample_ids: set):
    preds_intent, preds_action, judge_scores, records, llm_modes = [], [], [], [], []
    for _, row in rows.iterrows():
        out = handler_fn(row["customer_text"])
        preds_intent.append(out["intent"])
        preds_action.append(out["action"])
        llm_modes.append(out.get("llm_mode", "n/a"))

        if row["golden_id"] in judge_sample_ids:
            jr = judge.judge_reply(row["customer_text"], out["draft_reply"], row.get("brand_reply_text", ""))
            score = jr.get("score")
            reasoning = jr.get("reasoning", "")
        else:
            score, reasoning = None, "not sampled for judging"
        judge_scores.append(score)

        records.append({
            "golden_id": row.get("golden_id"),
            "system": name,
            "customer_text": row["customer_text"],
            "human_intent": row["human_intent"],
            "pred_intent": out["intent"],
            "human_action": row["human_action"],
            "pred_action": out["action"],
            "pred_reason": out.get("reason", ""),
            "draft_reply": out["draft_reply"],
            "judge_score": score,
            "judge_reasoning": reasoning,
            "llm_mode": out.get("llm_mode", "n/a"),
        })
    return preds_intent, preds_action, judge_scores, records, llm_modes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default="data/golden_eval/golden_labeled.csv")
    ap.add_argument("--pairs", default="data/processed/spotifycares_pairs.csv")
    ap.add_argument("--out_dir", default="eval/results")
    ap.add_argument("--sample_n", type=int, default=None,
                    help="Use only N labeled rows (random sample) -- for fast iteration before the full run.")
    ap.add_argument("--judge_sample_n", type=int, default=40,
                    help="Judge-score only N rows per system (not all of them) to cut API calls. "
                         "Use a value >= len(rows) to judge every row.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if not os.path.exists(args.golden):
        print(f"ERROR: {args.golden} does not exist yet. Label data/golden_eval/golden_unlabeled.csv "
              f"and save it as {args.golden} first.")
        sys.exit(1)

    rows = load_labeled_golden(args.golden)
    print(f"Loaded {len(rows)} labeled golden rows out of file total.")
    if len(rows) < MIN_LABELED_ROWS:
        print(f"ERROR: only {len(rows)} labeled rows (< {MIN_LABELED_ROWS} minimum). "
              f"Label more before running a real eval. Aborting.")
        sys.exit(1)

    if args.sample_n and args.sample_n < len(rows):
        rows = rows.sample(n=args.sample_n, random_state=1).reset_index(drop=True)
        print(f"--sample_n set: using a random {len(rows)}-row subsample for this run.")

    judge_n = min(args.judge_sample_n, len(rows))
    judge_sample_ids = set(rows.sample(n=judge_n, random_state=2)["golden_id"])
    print(f"Judging {judge_n} of {len(rows)} rows per system "
          f"(intent/action metrics still computed on all {len(rows)}).")

    agent = SupportAgent(pairs_csv=args.pairs)
    trivial = TrivialBaseline(pairs_csv=args.pairs)
    simple = SimpleBaseline(pairs_csv=args.pairs)
    judge = LLMClient()

    systems = {
        "llm_agent": agent.handle,
        "baseline_trivial": trivial.handle,
        "baseline_simple": simple.handle,
    }

    all_records = []
    summary = {"generated_at": datetime.now(timezone.utc).isoformat(), "n_labeled_rows": len(rows),
               "judge_sample_n_per_system": judge_n, "systems": {}}
    any_mock = False

    for name, fn in systems.items():
        print(f"Running {name} on {len(rows)} rows...")
        preds_intent, preds_action, judge_scores, records, llm_modes = run_system(name, fn, rows, judge, judge_sample_ids)
        all_records.extend(records)

        mock_used = any(m == "mock" for m in llm_modes) or judge.mode == "mock"
        any_mock = any_mock or mock_used

        summary["systems"][name] = {
            "intent_accuracy": intent_accuracy(preds_intent, rows["human_intent"].tolist()),
            "intent_per_class": per_class_report(preds_intent, rows["human_intent"].tolist()),
            "action_metrics": action_confusion(preds_action, rows["human_action"].tolist()),
            "judge_quality": judge_score_summary(judge_scores),
            "ran_in_mock_mode": mock_used,
        }

    summary["headline_reportable"] = not any_mock
    if any_mock:
        print("\n*** WARNING: at least one system/judge ran in MOCK mode (no ANTHROPIC_API_KEY set). ***")
        print("*** These numbers prove the harness works but MUST NOT be quoted as real results. ***\n")

    preds_path = os.path.join(args.out_dir, "predictions.csv")
    summary_path = os.path.join(args.out_dir, "summary.json")
    pd.DataFrame(all_records).to_csv(preds_path, index=False)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote {preds_path}")
    print(f"Wrote {summary_path}")
    print("\n--- Quick summary ---")
    for name, s in summary["systems"].items():
        print(f"{name}: intent_acc={s['intent_accuracy']:.2f} "
              f"escalate_f1={s['action_metrics']['escalate_f1']:.2f} "
              f"unsafe_auto_handle_rate={s['action_metrics']['unsafe_auto_handle_rate']:.2f} "
              f"judge_mean={s['judge_quality']['mean']:.2f} "
              f"(mock={s['ran_in_mock_mode']})")


if __name__ == "__main__":
    main()