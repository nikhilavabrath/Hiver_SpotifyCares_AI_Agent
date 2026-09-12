"""
Metric functions shared by run_eval.py.

Kept separate from run_eval.py so unit-testing metrics doesn't require
running the (slow, API-calling) full pipeline.
"""
from collections import Counter


def intent_accuracy(preds: list, golds: list) -> float:
    assert len(preds) == len(golds)
    if not preds:
        return float("nan")
    correct = sum(p == g for p, g in zip(preds, golds))
    return correct / len(preds)


def per_class_report(preds: list, golds: list) -> dict:
    """Precision/recall/F1 per gold intent label, macro-averaged too."""
    labels = sorted(set(golds) | set(preds))
    report = {}
    for label in labels:
        tp = sum(1 for p, g in zip(preds, golds) if p == label and g == label)
        fp = sum(1 for p, g in zip(preds, golds) if p == label and g != label)
        fn = sum(1 for p, g in zip(preds, golds) if p != label and g == label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        support = sum(1 for g in golds if g == label)
        report[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
    macro_f1 = sum(v["f1"] for v in report.values()) / len(report) if report else float("nan")
    return {"per_class": report, "macro_f1": macro_f1}


def action_confusion(pred_actions: list, gold_actions: list) -> dict:
    """
    2x2 confusion for auto_handle vs escalate.
    Framed around 'escalate' as the positive class, because a false negative
    here (should have escalated, agent auto-handled) is the costly error --
    that's a real customer getting a possibly-wrong autonomous reply.
    """
    tp = fp = fn = tn = 0
    for p, g in zip(pred_actions, gold_actions):
        if g == "escalate" and p == "escalate":
            tp += 1
        elif g != "escalate" and p == "escalate":
            fp += 1
        elif g == "escalate" and p != "escalate":
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "escalate_precision": precision,
        "escalate_recall": recall,
        "escalate_f1": f1,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "unsafe_auto_handle_rate": fn / len(gold_actions) if gold_actions else float("nan"),
    }


def judge_score_summary(scores: list) -> dict:
    valid = [s for s in scores if s is not None]
    if not valid:
        return {"mean": float("nan"), "n": 0}
    return {"mean": sum(valid) / len(valid), "n": len(valid), "distribution": dict(Counter(valid))}


def agreement_with_human(judge_scores: list, human_scores: list, tolerance: int = 1) -> dict:
    """
    Judge-vs-human agreement: exact match rate, within-tolerance match rate,
    and Pearson correlation. This is what the assignment's 'evidence your
    judge agrees with a human' section is built from.
    """
    pairs = [(j, h) for j, h in zip(judge_scores, human_scores) if j is not None and h is not None]
    if not pairs:
        return {"n": 0}
    exact = sum(1 for j, h in pairs if j == h) / len(pairs)
    within_tol = sum(1 for j, h in pairs if abs(j - h) <= tolerance) / len(pairs)

    js = [j for j, _ in pairs]
    hs = [h for _, h in pairs]
    n = len(pairs)
    mean_j, mean_h = sum(js) / n, sum(hs) / n
    cov = sum((j - mean_j) * (h - mean_h) for j, h in pairs)
    var_j = sum((j - mean_j) ** 2 for j in js)
    var_h = sum((h - mean_h) ** 2 for h in hs)
    pearson = cov / ((var_j * var_h) ** 0.5) if var_j and var_h else float("nan")

    return {
        "n": n,
        "exact_match_rate": exact,
        f"within_{tolerance}_match_rate": within_tol,
        "pearson_r": pearson,
    }
