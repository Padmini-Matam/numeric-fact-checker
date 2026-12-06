"""
Scoring for the Numeric Fact-Checker. Used for both the baseline and the fine-tuned model.

Metrics
- format_ok:        response has the four fields VERDICT / ERROR_TYPE / CORRECT_VALUE / EXPLANATION
- verdict_acc:      CORRECT vs INCORRECT matches gold
- error_type_acc:   on rows whose gold is INCORRECT, the named error type matches gold
- value_acc:        CORRECT_VALUE matches the gold value (within half a unit of the gold's last decimal)
- false_alarm_rate: share of gold-CORRECT rows the model called INCORRECT (lower is better)
- miss_rate:        share of gold-INCORRECT rows the model called CORRECT (lower is better)
"""
import json
import re

NUM = r"-?\d[\d,]*(?:\.\d+)?"
TYPES = {"none", "arithmetic", "percentage_base", "rounding", "unit_scale",
         "wrong_reference", "digit_transposition"}

SYSTEM_PROMPT = (
    "You are a numeric fact-checker. Recompute the figure asked about from the SOURCE, decide whether the "
    "CLAIMED ANSWER is correct, and reply in exactly four lines, working first and decision last:\n"
    "EXPLANATION: <the recomputation, then whether the claimed answer matches>\n"
    "CORRECT_VALUE: <correct number with unit>\n"
    "VERDICT: CORRECT or INCORRECT\n"
    "ERROR_TYPE: none | arithmetic | percentage_base | rounding | unit_scale | wrong_reference | digit_transposition\n"
    "Error types: arithmetic = wrong sum, difference, product or average; percentage_base = percentage computed "
    "on the wrong base; rounding = rounded wrongly or to the wrong number of decimals; unit_scale = wrong unit or "
    "scale (e.g. lakh vs million, thousands vs millions); wrong_reference = value taken from the wrong row, column "
    "or period; digit_transposition = two adjacent digits swapped. Use ERROR_TYPE none when the claim is correct."
)


# Three worked examples for few-shot baselines (generated with a separate seed; not in train or test)
FEW_SHOT_EXAMPLES = [('SOURCE:\nMonthly sales report:\n| Product | Units sold | Unit price (EUR) |\n|---|---|---|\n| Office chairs | 3,083 | 247.31 |\n| Solar inverters | 3,122 | 517.60 |\n| Cotton fabric | 3,588 | 395.31 |\n| Safety helmets | 2,932 | 6.16 |\n| Door locks | 987 | 302.99 |\n\nQUESTION: What share of total sales revenue came from Solar inverters, rounded to one decimal place?\nCLAIMED ANSWER: 64.7%', 'EXPLANATION: Recomputing, Solar inverters revenue 3,122 x 517.6 = 1,615,947.2, total revenue across all products (units x price, summed) = 4,113,888.46, and 1,615,947.2 / 4,113,888.46 x 100 = 39.2803%, which gives 39.3%. The claimed 64.7% does not match: it divides by the revenue of the other products instead of total revenue.\nCORRECT_VALUE: 39.3%\nVERDICT: INCORRECT\nERROR_TYPE: percentage_base'), ('SOURCE:\nSurvey summary:\n| Region | Population 2011 (lakh) | Population 2021 (lakh) | Households 2021 (lakh) |\n|---|---|---|---|\n| East Zone | 17.9 | 17.9 | 5.19 |\n| Plains District | 62.5 | 72.9 | 21.68 |\n| North Zone | 39.5 | 42.8 | 11.30 |\n| Hill District | 84.5 | 84.3 | 20.59 |\n| Coastal District | 58.0 | 63.3 | 16.11 |\n\nQUESTION: What is the total 2021 population of all regions in million, rounded to two decimal places?\nCLAIMED ANSWER: 28.12 million', 'EXPLANATION: Recomputing, 1 million = 10 lakh, and (17.9 + 72.9 + 42.8 + 84.3 + 63.3) / 10 = 28.12 million, which gives 28.12 million. The claimed 28.12 million matches this value.\nCORRECT_VALUE: 28.12 million\nVERDICT: CORRECT\nERROR_TYPE: none'), ('SOURCE:\nQuarterly results of a retail chain:\n| Quarter | Revenue (EUR thousand) | Expenses (EUR thousand) |\n|---|---|---|\n| Q1 2026 | 253.4 | 160.6 |\n| Q2 2026 | 288.6 | 236.7 |\n| Q3 2026 | 278.0 | 194.7 |\n| Q4 2026 | 306.2 | 258.6 |\n\nQUESTION: What was the total revenue for the four quarters in EUR million, rounded to two decimal places?\nCLAIMED ANSWER: EUR 11.26 million', 'EXPLANATION: Recomputing, (253.4 + 288.6 + 278 + 306.2) / 1,000 = 1.1262 million, which gives EUR 1.13 million. The claimed EUR 11.26 does not match: it million divides by 100 instead of 1,000 when converting to millions.\nCORRECT_VALUE: EUR 1.13 million\nVERDICT: INCORRECT\nERROR_TYPE: unit_scale')]


def parse(text):
    out = {}
    for key in ["VERDICT", "ERROR_TYPE", "CORRECT_VALUE", "EXPLANATION"]:
        m = re.search(rf"{key}\s*:\s*(.+)", text or "")
        out[key] = m.group(1).strip().strip("*").strip() if m else None
    v = (out["VERDICT"] or "").upper()
    out["VERDICT"] = "INCORRECT" if "INCORRECT" in v else ("CORRECT" if "CORRECT" in v else None)
    # take the first word only: base models often keep writing on the same line ("none täglich")
    raw = (out["ERROR_TYPE"] or "").strip().strip("`*").lower()
    # match a known type at the start only: base models often keep writing on the same line
    # ("none täglich", "unit_scaleintialized")
    t = next((k for k in sorted(TYPES, key=len, reverse=True) if raw.startswith(k)), None)
    out["ERROR_TYPE"] = t
    out["format_ok"] = all(out[k] for k in ["VERDICT", "ERROR_TYPE", "CORRECT_VALUE", "EXPLANATION"])
    return out


def num(s):
    m = re.search(NUM, s or "")
    return float(m.group().replace(",", "")) if m else None


def value_match(pred, gold):
    g, p = num(gold), num(pred)
    if g is None or p is None:
        return False
    m = re.search(NUM, gold)
    dec = len(m.group().split(".")[1]) if "." in m.group() else 0
    return abs(p - g) <= 0.5 * 10 ** -dec + 1e-9


def score(gold_completions, predictions, error_types):
    """gold_completions, predictions: lists of strings; error_types: gold error_type per row."""
    n = len(gold_completions)
    rows = []
    for gc, pr, et in zip(gold_completions, predictions, error_types):
        g, p = parse(gc), parse(pr)
        rows.append(dict(
            error_type=et,
            format_ok=p["format_ok"],
            verdict_ok=p["VERDICT"] == g["VERDICT"],
            type_ok=(p["ERROR_TYPE"] == g["ERROR_TYPE"]) if g["VERDICT"] == "INCORRECT" else None,
            value_ok=value_match(p["CORRECT_VALUE"], g["CORRECT_VALUE"]),
            false_alarm=(p["VERDICT"] != "CORRECT") if g["VERDICT"] == "CORRECT" else None,
            miss=(p["VERDICT"] == "CORRECT") if g["VERDICT"] == "INCORRECT" else None,
        ))

    def mean(key, subset=None):
        vals = [r[key] for r in (subset or rows) if r[key] is not None]
        return round(100 * sum(vals) / len(vals), 1) if vals else None

    metrics = dict(n=n,
                   format_ok=mean("format_ok"),
                   verdict_acc=mean("verdict_ok"),
                   error_type_acc=mean("type_ok"),
                   value_acc=mean("value_ok"),
                   false_alarm_rate=mean("false_alarm"),
                   miss_rate=mean("miss"))
    by_type = {}
    for t in sorted({r["error_type"] for r in rows}):
        sub = [r for r in rows if r["error_type"] == t]
        by_type[t] = dict(n=len(sub), verdict_acc=mean("verdict_ok", sub),
                          error_type_acc=mean("type_ok", sub), value_acc=mean("value_ok", sub))
    metrics["by_error_type"] = by_type
    return metrics, rows


if __name__ == "__main__":
    import csv
    import random
    import sys
    rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
    gold = [r["completion"] for r in rows]
    et = [r["error_type"] for r in rows]
    print("gold vs gold:", json.dumps(score(gold, gold, et)[0])[:200])
    rnd = random.Random(0)
    always_correct = ["VERDICT: CORRECT\nERROR_TYPE: none\nCORRECT_VALUE: 0\nEXPLANATION: ok"] * len(gold)
    print("always CORRECT:", {k: v for k, v in score(gold, always_correct, et)[0].items() if k != "by_error_type"})
