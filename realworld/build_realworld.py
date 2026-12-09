"""
Check hand-written real-world claims and turn them into a test file in the same format as data/test.csv.

    python realworld/build_realworld.py realworld/realworld_claims.txt data/realworld_test.csv

For every claim it checks that all fields are present, recomputes WORKING and compares it with
CORRECT_VALUE (at the precision CORRECT_VALUE is written to), checks that VERDICT, ERROR_TYPE and the
claimed answer agree, and checks the signature of digit-swap, unit-scale and rounding errors.
Problems are listed per claim; the CSV is written only when there are none (use --force to write anyway).
"""
import ast
import csv
import operator
import re
import sys
from collections import Counter

TYPES = {"none", "arithmetic", "percentage_base", "rounding", "unit_scale", "wrong_reference",
         "digit_transposition"}
FIELDS = ["SOURCE_NAME", "SOURCE_URL", "QUESTION", "CLAIMED ANSWER", "CORRECT_VALUE", "WORKING",
          "VERDICT", "ERROR_TYPE", "ERROR_NOTE"]
NUM = r"-?\d[\d,]*(?:\.\d+)?"
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_eval(expr):
    """Evaluate plain arithmetic only (numbers, + - * / ** and brackets)."""
    expr = expr.replace("×", "*").replace("x", "*").replace("÷", "/").replace("^", "**")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](ev(node.operand))
        raise ValueError("only numbers and + - * / ( ) are allowed")
    return ev(ast.parse(expr, mode="eval"))


def num(s):
    m = re.search(NUM, s or "")
    return float(m.group().replace(",", "")) if m else None


def decimals(s):
    m = re.search(NUM, s or "")
    return len(m.group().split(".")[1]) if m and "." in m.group() else 0


def parse(path):
    text = open(path, encoding="utf-8").read()
    blocks = re.split(r"^###\s*\S*\s*$", text, flags=re.M)[1:]
    claims = []
    for i, b in enumerate(blocks, 1):
        lines = [l for l in b.strip("\n").split("\n") if not l.startswith("#")]
        c, src, in_src = {"n": i}, [], False
        for l in lines:
            key = l.split(":", 1)[0].strip() if ":" in l else None
            if l.strip() == "SOURCE:" or l.startswith("SOURCE:") and key == "SOURCE":
                in_src = True
                rest = l.split(":", 1)[1].strip()
                if rest:
                    src.append(rest)
                continue
            if key in FIELDS:
                in_src = False
                c[key] = l.split(":", 1)[1].strip()
            elif in_src:
                src.append(l)
        c["SOURCE"] = "\n".join(src).strip()
        claims.append(c)
    return claims


def check(c):
    p = []
    for f in FIELDS + ["SOURCE"]:
        if not c.get(f):
            p.append(f"missing {f}")
    if p:
        return p
    if "EXAMPLE ONLY" in c["SOURCE_NAME"]:
        p.append("example block still present: delete it")
    v, t = c["VERDICT"].upper(), c["ERROR_TYPE"].lower()
    if v not in ("CORRECT", "INCORRECT"):
        p.append("VERDICT must be CORRECT or INCORRECT")
    if t not in TYPES:
        p.append(f"ERROR_TYPE '{t}' is not one of the seven types")
    if (v == "CORRECT") != (t == "none"):
        p.append("VERDICT and ERROR_TYPE disagree (CORRECT goes with none)")
    cv, cl = num(c["CORRECT_VALUE"]), num(c["CLAIMED ANSWER"])
    if cv is None or cl is None:
        p.append("CORRECT_VALUE and CLAIMED ANSWER must contain a number")
        return p
    try:
        w = safe_eval(c["WORKING"].replace(",", ""))
        d = decimals(c["CORRECT_VALUE"])
        if abs(w - cv) > 0.5 * 10 ** -d + 1e-9:
            p.append(f"WORKING gives {w:.6g}, which does not round to CORRECT_VALUE {c['CORRECT_VALUE']}")
    except Exception as e:  # noqa: BLE001
        p.append(f"WORKING could not be calculated ({e})")
    same = c["CLAIMED ANSWER"].replace(" ", "") == c["CORRECT_VALUE"].replace(" ", "")
    if v == "CORRECT" and not same:
        p.append("VERDICT is CORRECT but CLAIMED ANSWER differs from CORRECT_VALUE")
    if v == "INCORRECT" and (same or cl == cv):
        p.append("VERDICT is INCORRECT but the claimed answer equals the correct value")
    if t == "digit_transposition":
        a, b = re.sub(r"\D", "", c["CLAIMED ANSWER"]), re.sub(r"\D", "", c["CORRECT_VALUE"])
        if sorted(a) != sorted(b):
            p.append("digit_transposition: the claim should use the same digits as the correct value")
    if t == "unit_scale" and cv and cl:
        import math
        r = abs(cl / cv)
        if r <= 0 or abs(math.log10(r) - round(math.log10(r))) > 0.02:
            p.append("unit_scale: the claim is usually a power of 10 (10, 100, 1,000...) away from the correct value")
    if t == "rounding" and abs(cl - cv) > 10 ** -min(decimals(c["CORRECT_VALUE"]), max(decimals(c["CLAIMED ANSWER"]), 0)) + 1e-9:
        p.append("rounding: the claim should differ from the correct value only in the last digit or decimal places")
    return p


def to_row(c):
    t, v = c["ERROR_TYPE"].lower(), c["VERDICT"].upper()
    prompt = f"SOURCE:\n{c['SOURCE']}\n\nQUESTION: {c['QUESTION']}\nCLAIMED ANSWER: {c['CLAIMED ANSWER']}"
    tail = ("matches this value." if v == "CORRECT"
            else f"does not match: it {c['ERROR_NOTE'].rstrip('.')}.")
    expl = (f"Recomputing, {c['WORKING']} = {safe_eval(c['WORKING'].replace(',', '')):.6g}, which gives "
            f"{c['CORRECT_VALUE']}. The claimed {c['CLAIMED ANSWER']} {tail}")
    completion = f"EXPLANATION: {expl}\nCORRECT_VALUE: {c['CORRECT_VALUE']}\nVERDICT: {v}\nERROR_TYPE: {t}"
    indian = bool(re.search(r"(?i)\blakh|\bcrore|\bRs\b|₹|\d,\d\d,\d\d\d", prompt))
    return dict(prompt=prompt, completion=completion, error_type=t, verdict=v, doc_type="real_world",
                question_type="", number_format="indian" if indian else "international",
                source_name=c["SOURCE_NAME"], source_url=c["SOURCE_URL"])


if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    claims = parse(src)
    bad = 0
    for c in claims:
        p = check(c)
        if p:
            bad += 1
            print(f"### {c['n']}  ({c.get('SOURCE_NAME', '?')[:50]})")
            for x in p:
                print("   -", x)
    good = [c for c in claims if not check(c)]
    print(f"\n{len(claims)} claims, {len(claims) - bad} pass, {bad} need fixing")
    print("labels:", dict(Counter(c.get("ERROR_TYPE", "?").lower() for c in good)))
    if bad and "--force" not in sys.argv:
        print("Not writing the CSV until every claim passes (or run with --force to write only the passing ones).")
        sys.exit(1)
    rows = [to_row(c) for c in good]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")
