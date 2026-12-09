"""Calculator check for the Numeric Fact-Checker.

The model shows its working in the EXPLANATION line, for example
    "Recomputing, (100 - 80) / 80 x 100 = 25%, which gives 25.0%."
A language model can set up a calculation correctly and still get the arithmetic wrong. This module
re-runs every "expression = result" the model wrote, with exact arithmetic, and then:

1. Arithmetic check: if a step is wrong, it recomputes the chain (carrying corrected results forward),
   rewrites CORRECT_VALUE, and decides the verdict again by comparing the claim with that value.
2. Consistency check: the verdict must agree with the model's own correct value. A model that writes
   "correct value 1,02,098" and then says the claim "1,02,198" matches is corrected to INCORRECT.

It never looks at the answer key: it uses only the prompt (source, question, claim) and the model's
own output. It cannot fix a wrong setup (wrong row, wrong base); those still need the model or a human.

Usage:
    from calc_check import verify
    new_text, info = verify(prompt, model_output)
"""
import ast
import operator
import re

NUMTOK = r"\d+(?:,\d+)*(?:\.\d+)?"                       # 1,234.5 or 12,34,567 (a comma only inside a number)
EXPR = r"(?:" + NUMTOK + r"%?|[\s+\-x×*/()|−])+"          # numbers, operators, brackets, |abs| bars, spaces
EQ = re.compile(r"(" + EXPR + r")=\s*(-?" + NUMTOK + r"(?:e[+-]?\d+)?)")
NUM_ANY = re.compile(r"-?" + NUMTOK)
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.USub: operator.neg, ast.UAdd: operator.pos}
REL_TOL = 1e-4   # the model may carry rounded intermediate values forward (36.0567 x 1,000)


# ------------------------------------------------------------------ arithmetic
def safe_eval(expr):
    """Evaluate + - * / and abs() on numbers only. Anything else raises ValueError."""
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "abs" and len(n.args) == 1:
            return abs(ev(n.args[0]))
        raise ValueError("unsupported expression")
    return ev(ast.parse(expr, mode="eval"))


def to_python(expr):
    """'(1,00,000 - 80) / 80 x 12.5%' -> '(100000 - 80) / 80 * (12.5/100)'"""
    e = expr.strip().replace("×", "*").replace("−", "-")
    e = re.sub(r"(?<=[\d)\s])x(?=[\s\d(])", "*", e)
    e = re.sub(NUMTOK + r"%?", lambda m: ("(" + m.group()[:-1].replace(",", "") + "/100)")
               if m.group().endswith("%") else m.group().replace(",", ""), e)
    return re.sub(r"\|([^|]+)\|", r"abs(\1)", e)


def _decs(s):
    m = NUM_ANY.search(s or "")
    return len(m.group().split(".")[1]) if m and "." in m.group() else 0


def _num(s):
    m = NUM_ANY.search(s or "")
    return float(m.group().replace(",", "")) if m else None


def _tolerance(rhs, written):
    mant = rhs.split("e")[0]
    dec = len(mant.split(".")[1]) if "." in mant else 0
    return (0.5 * 10 ** -dec if "e" not in rhs else 0) + REL_TOL * abs(written) + 1e-9


def steps(explanation):
    """Every 'expression = result' step in the explanation, re-run exactly."""
    out, fixed = [], {}
    for m in EQ.finditer(explanation or ""):
        lhs = m.group(1).strip().lstrip("+-x×*/− ")
        if not re.search(r"[+\-x×*/−]", lhs) or not re.search(r"\d", lhs):
            continue                                   # "1 million = 10 lakh" is a definition, not a sum
        expr = lhs
        for w, c in fixed.items():                     # carry corrected results into later steps
            expr = re.sub(r"(?<![\d,.])" + re.escape(w) + r"(?![\d,])", repr(c), expr)
        try:
            as_written, corrected = safe_eval(to_python(lhs)), safe_eval(to_python(expr))
        except (ValueError, SyntaxError, ZeroDivisionError):
            continue
        rhs = m.group(2)
        written = float(rhs.replace(",", ""))
        ok = abs(as_written - written) <= _tolerance(rhs, written)
        if abs(corrected - written) > _tolerance(rhs, written):
            fixed[rhs] = corrected
        out.append(dict(expr=lhs, written=written, computed=as_written, corrected=corrected, ok=ok))
    return out


# ------------------------------------------------------------------ helpers for the verdict
def _fmt(x, like):
    """Write x in place of the number in `like`, with its decimals and Indian or international grouping."""
    m = NUM_ANY.search(like)
    tok = m.group()
    dec = _decs(tok)
    whole, _, frac = f"{abs(x):.{dec}f}".partition(".")
    if "," in tok:
        groups = tok.lstrip("-").split(".")[0].split(",")
        if len(groups) > 2 and len(groups[-2]) == 2 and len(whole) > 3:      # Indian: 12,34,567
            head, tail = whole[:-3], whole[-3:]
            whole = ",".join([head[max(0, i - 2):i] for i in range(len(head), 0, -2)][::-1]) + "," + tail
        else:
            whole = f"{int(whole):,}"
    out = ("-" if x < 0 else "") + whole + ("." + frac if frac else "")
    return like[:m.start()] + out + like[m.end():]


def _guess_type(claim, correct, dec):
    """Name the slip from the numbers alone, used only when the model had called the claim correct."""
    if correct == 0:
        return "arithmetic"
    r = claim / correct
    for k in (10, 100, 1000, 1e5, 1e6, 1e7):
        if abs(r - k) / k < 0.02 or abs(r * k - 1) < 0.02:
            return "unit_scale"
    a, b = f"{abs(claim):.{dec}f}", f"{abs(correct):.{dec}f}"
    if len(a) == len(b) and sorted(a) == sorted(b) and sum(x != y for x, y in zip(a, b)) == 2:
        return "digit_transposition"
    if abs(claim - correct) <= 1.01 * 10 ** -dec:
        return "rounding"
    return "arithmetic"


def _same(claim_s, value_s):
    """The claim equals the value at the value's precision, written with the same number of decimals."""
    claim, val = _num(claim_s), _num(value_s)
    dec = _decs(value_s)
    return abs(claim - val) <= 0.5 * 10 ** -dec + 1e-9 and _decs(claim_s) == dec


def _unit_words(s):
    return re.sub(r"[\d,.\s₹$%-]+", " ", (s or "").lower()).split()


def _write(exp, value, verdict, etype, note):
    return f"EXPLANATION: {exp} [{note}]\nCORRECT_VALUE: {value}\nVERDICT: {verdict}\nERROR_TYPE: {etype}"


# ------------------------------------------------------------------ the check
def verify(prompt, prediction, parse=None):
    """Return (prediction_text, info). The text is unchanged unless a check corrected it.
    info: flagged (a step was wrong), changed, checks (which ones fired), needs_review."""
    if parse is None:
        from eval_core import parse
    info = dict(flagged=False, changed=False, checks=[], needs_review=False, fixes=[])
    p = parse(prediction)
    m_claim = re.search(r"CLAIMED ANSWER:\s*(.+)", prompt or "")
    if not p.get("format_ok") or not m_claim or _num(p["CORRECT_VALUE"]) is None or _num(m_claim.group(1)) is None:
        return prediction, info
    claim_s = m_claim.group(1).strip()
    exp, value, verdict, etype = p["EXPLANATION"], p["CORRECT_VALUE"], p["VERDICT"], p["ERROR_TYPE"]

    # 1. arithmetic check
    st = steps(exp.split("which gives")[0])
    if any(not s["ok"] for s in st):
        info["flagged"] = True
        last = st[-1]
        if last["written"] and abs(_num(value) / last["written"] - 1) <= 0.01:
            new_value = _fmt(last["corrected"], value)
            if new_value != value:
                value = new_value
                info["fixes"] = [f"{s['expr']} = {s['computed']:.6g}, not {s['written']:g}" for s in st if not s["ok"]]
                if _same(claim_s, value):
                    verdict, etype = "CORRECT", "none"
                else:
                    if verdict != "INCORRECT" or etype == "none":
                        etype = _guess_type(_num(claim_s), _num(value), _decs(value))
                    verdict = "INCORRECT"
                info["checks"].append("arithmetic")
        else:
            info["needs_review"] = True        # a unit step the calculator cannot follow: flag it for a human

    # 2. consistency check: the verdict must agree with the model's own correct value
    same = _same(claim_s, value)
    if verdict == "CORRECT" and not same:
        verdict, etype = "INCORRECT", _guess_type(_num(claim_s), _num(value), _decs(value))
        info["checks"].append("consistency")
    elif verdict == "INCORRECT" and same and _unit_words(claim_s) == _unit_words(value):
        verdict, etype = "CORRECT", "none"
        info["checks"].append("consistency")

    if not info["checks"]:
        return prediction, info
    info["changed"] = True
    parts = []
    if "arithmetic" in info["checks"]:
        parts.append("calculator check: " + "; ".join(info["fixes"]))
    if "consistency" in info["checks"]:
        parts.append("consistency check: the claim does not equal the correct value" if verdict == "INCORRECT"
                     else "consistency check: the claim equals the correct value")
    note = " | ".join(parts)
    return _write(exp, value, verdict, etype, note), info


if __name__ == "__main__":
    prompt = "SOURCE:\n| Q | Revenue |\n|---|---|\n| Q2 | 80 |\n| Q3 | 100 |\n\nQUESTION: Growth?\nCLAIMED ANSWER: 25.0%"
    slipped = ("EXPLANATION: Recomputing, (100 - 80) / 80 x 100 = 20%, which gives 20.0%. The claimed 25.0% does not match.\n"
               "CORRECT_VALUE: 20.0%\nVERDICT: INCORRECT\nERROR_TYPE: percentage_base")
    text, info = verify(prompt, slipped)
    assert "VERDICT: CORRECT" in text and "25.0%" in text, text
    inconsistent = ("EXPLANATION: Recomputing, 12,15,003 - 11,12,905 = 1,02,098, which gives 1,02,098 crore. It matches.\n"
                    "CORRECT_VALUE: 1,02,098 crore\nVERDICT: CORRECT\nERROR_TYPE: none")
    text, info = verify(prompt.replace("25.0%", "1,02,198 crore"), inconsistent)
    assert "VERDICT: INCORRECT" in text, text
    print("calc_check self-test passed")
