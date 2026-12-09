"""
Independent checks on a generated CSV. Does not import the generator.

1. Format: exactly 4 completion lines in the right order; prompt has SOURCE/QUESTION/CLAIMED ANSWER.
2. Label consistency: CORRECT => claim == CORRECT_VALUE; INCORRECT => claim != CORRECT_VALUE.
3. Arithmetic: re-evaluates the calculation in the explanation and checks it rounds to CORRECT_VALUE.
4. Numbers used in the calculation appear in the source table/passage.
5. Error-type signatures (digit swap keeps the same digits, unit_scale is a power of 10, rounding is within one unit).
"""
import csv
import math
import re
import sys
from collections import Counter

NUM = r"-?\d[\d,]*(?:\.\d+)?"


def val(s):
    m = re.search(NUM, s)
    return float(m.group().replace(",", "")) if m else None


def decs(s):
    m = re.search(NUM, s)
    t = m.group() if m else ""
    return len(t.split(".")[1]) if "." in t else 0


def check(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    fails = Counter()
    bad_rows = []
    for k, r in enumerate(rows):
        p, c = r["prompt"], r["completion"]
        problems = []
        lines = c.split("\n")
        ORDER = ["EXPLANATION", "CORRECT_VALUE", "VERDICT", "ERROR_TYPE"]   # reasoning first, decision last
        if [l.split(":")[0] for l in lines] != ORDER:
            problems.append("format")
        if not (p.startswith("SOURCE:\n") and "\nQUESTION: " in p and "\nCLAIMED ANSWER: " in p):
            problems.append("prompt_format")
        f = {l.split(": ", 1)[0]: l.split(": ", 1)[1] for l in lines if ": " in l}
        verdict, etype = f.get("VERDICT", ""), f.get("ERROR_TYPE", "")
        cv_s, expl = f.get("CORRECT_VALUE", ""), f.get("EXPLANATION", "")
        claim_s = p.split("\nCLAIMED ANSWER: ", 1)[1].strip()
        cv, cl = val(cv_s), val(claim_s)
        if (verdict == "CORRECT") != (etype == "none"):
            problems.append("verdict_type")
        if verdict == "CORRECT" and claim_s != cv_s:
            problems.append("correct_but_differs")
        if verdict == "INCORRECT" and (claim_s == cv_s or cl == cv):
            problems.append("incorrect_but_same")

        # re-evaluate the main calculation in the explanation
        m = re.search(r"Recomputing, (.*), which gives", expl)
        calc = m.group(1) if m else ""
        if "EMI =" in calc:
            g = re.search(r"P = ([\d,]+), r = ([\d.]+)/12/100, n = (\d+)", calc)
            P_, a, n = float(g[1].replace(",", "")), float(g[2]), int(g[3])
            rr = a / 1200
            est = P_ * rr * (1 + rr) ** n / ((1 + rr) ** n - 1)
        else:
            last = re.split(r"; |, and |, so the gap is ", calc)[-1]
            lhs = last.rsplit(" = ", 1)[0]
            lhs = re.sub(r"[A-Za-z][A-Za-z -]*?(revenue|total|subtotal|GST|VAT|sales tax|mean)\b", "", lhs)
            absval = "|" in lhs
            lhs = lhs.replace("|", "")
            lhs = re.sub(r"(\d)%", r"\1/100", lhs)
            lhs = lhs.replace(" x ", "*").replace("(revenue = units x price for each product)", "")
            lhs = re.sub(r"(\d),(?=\d)", r"\1", lhs)
            lhs = re.sub(r"\b(lakh|crore|million|thousand|mg/L|ug/L)\b", "", lhs)
            try:
                est = eval(lhs, {"__builtins__": {}})
                if absval:
                    est = abs(est)
                if "x 100" in last or "*100" in lhs:
                    pass
            except Exception:
                est = None
                problems.append("calc_unparsed")
        if est is not None and cv is not None:
            d = decs(cv_s)
            if abs(round(est + 1e-12 * math.copysign(1, est), d) - cv) > 10 ** -d / 2 + 1e-9 \
                    and abs(est - cv) > 10 ** -d * 0.51:
                problems.append("calc_mismatch")

        # every operand that is multiplied, divided, added or subtracted must be a source value,
        # an intermediate result already shown in the same explanation, or a fixed constant
        src = p.split("\n\nQUESTION:")[0].replace(",", "")
        srcnums = [float(x) for x in re.findall(r"(?<![\w-])\d+(?:\.\d+)?", src)]
        # table columns, for derived values such as qty x rate or column totals
        # read the table in any layout: markdown (|), tab-separated or space-aligned; passages have none
        srclines = [ln for ln in p.split("\n\nQUESTION:")[0].split("\n")[1:] if ln.strip()]
        if any(ln.startswith("|") for ln in srclines):
            trs = [[c.strip() for c in ln.strip("|").split("|")] for ln in srclines
                   if ln.startswith("|") and not ln.startswith("|---")][1:]
        elif any("\t" in ln for ln in srclines):
            trs = [ln.split("\t") for ln in srclines if "\t" in ln][1:]
        else:
            grid = [re.split(r" {3,}", ln.strip()) for ln in srclines if re.search(r" {3,}", ln)]
            trs = grid[1:] if grid else []
        if not trs:
            # passage written as "Label: name value, name value. Label: ..." -> one row per sentence
            body_txt = " ".join(srclines[1:] if len(srclines) > 1 and srclines[0].endswith(":") else srclines)
            pieces = [pc.split(":", 1)[1] for pc in re.split(r"(?<=\.)\s+", body_txt) if ":" in pc]
            rows_ = [re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", pc) for pc in pieces]
            if len(rows_) >= 2 and len({len(r) for r in rows_}) == 1 and rows_[0]:
                trs = [["row"] + r for r in rows_]
        trs = [[c.replace(",", "").strip() for c in r] for r in trs]
        cols = [list(c) for c in zip(*trs)] if trs and len({len(r) for r in trs}) == 1 else []
        cols += trs  # transposed tables keep their series in rows
        numcols = []
        for col in cols:
            vals = []
            for x in col:
                try:
                    vals.append(float(x))
                except ValueError:
                    pass
            if len(vals) >= 2:
                numcols.append(vals)
        passage = not trs
        derived = set()
        for a_ in numcols:
            derived.add(round(sum(a_), 4))
            for b_ in numcols:
                if len(a_) != len(b_):
                    continue
                prods = [x * y for x, y in zip(a_, b_)]
                derived.update(round(x, 4) for x in prods)
                derived.add(round(sum(prods), 4))
        flat = calc.replace(",", "")
        shown = {float(x) for x in re.findall(r"= (-?\d+(?:\.\d+)?)", flat)}
        consts = {100.0, 1000.0, 100000.0, 10.0, 12.0, 1.0, float(len(trs))} | {float(len(c)) for c in numcols}
        if passage and "borrower" not in p:
            # passage-style sources: sums and products of the listed values
            vals = [float(x) for x in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", src)]
            derived |= {round(x * y, 4) for x in vals for y in vals}
            problems_passage = True
        body = re.sub(r"= -?\d+(?:\.\d+)?", "=", flat)
        for n_ in ([] if "EMI =" in calc else re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.%])", body)):
            x = float(n_)
            ok = (x in consts or x in shown or any(abs(x - y) < 1e-9 for y in srcnums)
                  or round(x, 4) in derived or any(abs(x - d_) < 5e-4 for d_ in derived))
            if not ok:
                problems.append("number_not_in_source:" + n_)
                break

        # error-type signatures
        if verdict == "INCORRECT" and cl is not None and cv not in (None, 0):
            if etype == "digit_transposition":
                a_ = re.sub(r"\D", "", claim_s); b_ = re.sub(r"\D", "", cv_s)
                if sorted(a_) != sorted(b_) or a_ == b_:
                    problems.append("digit_sig")
            if etype == "unit_scale":
                ratio = cl / cv if cv else 0
                if ratio <= 0 or abs(math.log10(ratio) - round(math.log10(ratio))) > 0.02:
                    problems.append("scale_sig")
                # direction of the stated reason must match the direction of the error
                bigger = ratio > 1
                says_bigger = any(k in expl for k in ["does not convert", "without converting", "treats 1 lakh as 10,000 ", "treats 1 lakh as 10,000.",
                                  "treats 1 lakh as 10,000\n", "divides by 10 instead of 100", "dividing by 10 instead of 100", "divides by 100 instead of 1,000",
                                  "divides by 1,000 instead of 1,00,000", "multiplies by 1,000,000", "treats 1 lakh as 10,00,000"])
                says_smaller = any(k in expl for k in ["divides by 1,000 instead of 100 ", "divides by 1,000,000",
                                   "reports the value in millions", "divides by 10,000 instead",
                                   "multiplies by 100 instead", "leaves the value in mg/L", "leaves the principal in thousands", "treats 1 thousand as 100",
                                   "divides by 100 instead of 10 ", "treats 1 lakh as 10,000 instead of 1,00,000"])
                if "leaves the principal in thousands" in expl or "treats 1 lakh as 10,000 instead of 1,00,000" in expl:
                    says_bigger = False
                if "does not convert the thousands total" in expl or "does not convert the lakh total" in expl or "does not convert lakh" in expl or "does not convert thousands" in expl:
                    says_smaller = False
                if bigger and not says_bigger or (not bigger) and not says_smaller:
                    problems.append("scale_direction")
            if etype == "arithmetic" and "train_v3" in path or etype == "arithmetic" and "layouts" in path:
                unit = 10 ** -decs(cv_s)
                if abs(cl - cv) < 3 * unit - 1e-9:
                    problems.append("arithmetic_too_small")
            if etype == "rounding" and abs(cl - cv) > 10 ** -min(decs(cv_s), max(decs(claim_s), 0)) + 1e-9:
                problems.append("rounding_sig")
        for pr in problems:
            fails[pr] += 1
        if problems:
            bad_rows.append((k, problems))

    print(f"{path}: {len(rows)} rows, {len(bad_rows)} rows with problems")
    for kname, v in fails.most_common():
        print(f"  {kname}: {v}")
    return rows, bad_rows


if __name__ == "__main__":
    for pth in sys.argv[1:]:
        rows, bad = check(pth)
        for k, prob in bad[:5]:
            print("----", k, prob)
            print(rows[k]["prompt"][-300:])
            print(rows[k]["completion"])
