"""
Numeric Fact-Checker dataset generator.

Every example is built in code: the source table, the question, the true value
(computed exactly), and -- for incorrect claims -- exactly one injected error of
a known type. Labels are therefore correct by construction.

Usage (exactly how the released files were made; see scripts/reproduce_data.sh):
    python generator.py --rows 5000 --seed 1  --out rebuilt/v1_train.csv
    python generator.py --rows 600  --seed 2  --out data/test.csv  --exclude rebuilt/v1_train.csv
    python generator.py --rows 8000 --seed 11 --out data/train.csv --exclude data/test.csv

Completions put the working first and the decision last:
    EXPLANATION / CORRECT_VALUE / VERDICT / ERROR_TYPE
"""
import argparse
import csv
import random
import re
from decimal import Decimal, ROUND_HALF_UP, ROUND_DOWN

STYLE = "v2"   # "v3" adds varied table layouts, smaller tables and more varied arithmetic slips


def nrows(rng, lo_v2, hi, lo_v3):
    """Number of table rows. v3 also allows smaller tables; v2 draws are unchanged."""
    return rng.randint(lo_v3 if STYLE == "v3" else lo_v2, hi)


ERROR_TYPES = ["arithmetic", "percentage_base", "rounding",
               "unit_scale", "wrong_reference", "digit_transposition"]

# --------------------------------------------------------------------------
# Number formatting
# --------------------------------------------------------------------------

def q(v, dec, mode=ROUND_HALF_UP):
    return Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-dec), rounding=mode)


def group_int(s, indian):
    if len(s) <= 3:
        return s
    if not indian:
        out = []
        while len(s) > 3:
            out.insert(0, s[-3:])
            s = s[:-3]
        return ",".join([s] + out)
    last3, rest = s[-3:], s[:-3]
    parts = []
    while len(rest) > 2:
        parts.insert(0, rest[-2:])
        rest = rest[:-2]
    if rest:
        parts.insert(0, rest)
    return ",".join(parts + [last3])


def fnum(d, dec, indian=False):
    """Format a Decimal already quantized to `dec` places."""
    s = format(d, "f")
    neg = s.startswith("-")
    s = s.lstrip("-")
    if "." in s:
        i, f = s.split(".")
    else:
        i, f = s, ""
    out = group_int(i, indian) + ("." + f if dec > 0 else "")
    return ("-" if neg else "") + out


def plain(v, indian=False, maxdec=4):
    """Readable number for explanation steps (no forced trailing zeros)."""
    d = q(v, maxdec)
    s = fnum(d, maxdec, indian)
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


class Unit:
    def __init__(self, pre="", post=""):
        self.pre, self.post = pre, post

    def show(self, d, dec, indian):
        return f"{self.pre}{fnum(d, dec, indian)}{self.post}"


# --------------------------------------------------------------------------
# Example container
# --------------------------------------------------------------------------

class Ex:
    """One fact-checking item before the claim is chosen."""

    def __init__(self, doc_type, question_type, number_format, source, question,
                 true, dec, unit, steps, indian=False):
        self.doc_type = doc_type
        self.question_type = question_type
        self.number_format = number_format
        self.source = source
        self.question = question
        self.true = true
        self.dec = dec
        self.unit = unit
        self.steps = steps
        self.indian = indian
        self.alts = {}          # error_type -> (value, reason)
        self.scales = []        # list of (factor, reason) for unit_scale
        self.rounding_ok = dec >= 1

    def show(self, v):
        return self.unit.show(q(v, self.dec), self.dec, self.indian)


# --------------------------------------------------------------------------
# Context helpers
# --------------------------------------------------------------------------

ITEMS = ["Steel rods", "Copper wire", "LED panels", "Ceiling fans", "Water pumps",
         "Solar inverters", "Office chairs", "Printer toner", "Cotton fabric",
         "PVC pipes", "Safety helmets", "Laptop bags", "Rice bran oil",
         "Ceramic tiles", "Bicycle tyres", "Notebooks", "Wall paint", "Door locks"]
HEADS = ["Salaries", "Rent", "Marketing", "Training", "Travel", "Utilities",
         "IT services", "Maintenance", "Research", "Legal fees", "Insurance"]
REGIONS = ["North Zone", "South Zone", "East Zone", "West Zone", "Central Zone",
           "Coastal District", "Hill District", "River District", "Plains District"]
ANALYTES = [("Nitrate", "mg/L"), ("Phosphate", "mg/L"), ("Iron", "mg/L"),
            ("Chloride", "mg/L"), ("Sulphate", "mg/L"), ("Fluoride", "mg/L")]
FIRMS = ["a mid-sized textile firm", "a regional logistics company",
         "a food-processing unit", "a software services company",
         "an auto-parts manufacturer", "a retail chain", "a pharmaceutical distributor"]


class Ctx:
    def __init__(self, rng, indian):
        self.rng = rng
        self.indian = indian
        if indian:
            self.cur = "Rs"
            self.small, self.big = "lakh", "crore"
            self.small_to_big = 100           # 100 lakh = 1 crore
            self.fmt = "indian"
        else:
            self.cur = rng.choice(["USD", "EUR"])
            self.small, self.big = "thousand", "million"
            self.small_to_big = 1000
            self.fmt = "international"

    def money(self, scale=""):
        if self.indian:
            return Unit("Rs ", f" {scale}" if scale else "")
        return Unit(f"{self.cur} ", f" {scale}" if scale else "")


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


def r1(rng, lo, hi, dec=1):
    return float(q(rng.uniform(lo, hi), dec))


def tag(prec):
    return {0: "rounded to the nearest whole number",
            1: "rounded to one decimal place",
            2: "rounded to two decimal places",
            3: "rounded to three decimal places"}[prec]


# --------------------------------------------------------------------------
# Templates
# --------------------------------------------------------------------------

def quarterly(rng, c):
    fy = rng.choice(["FY25", "FY26"]) if c.indian else rng.choice(["2025", "2026"])
    qs = [f"Q{i} {fy}" for i in range(1, 5)]
    rev = [r1(rng, 60, 900)]
    for _ in range(3):
        rev.append(float(q(rev[-1] * rng.uniform(0.9, 1.18), 1)))
    exp = [float(q(r * rng.uniform(0.6, 0.92), 1)) for r in rev]
    sc = c.small
    hdr = ["Quarter", f"Revenue ({c.cur} {sc})", f"Expenses ({c.cur} {sc})"]
    src = f"Quarterly results of {rng.choice(FIRMS)}:\n" + table(hdr, [
        (qs[i], fnum(q(rev[i], 1), 1, c.indian), fnum(q(exp[i], 1), 1, c.indian)) for i in range(4)])
    kind = rng.choice(["growth", "total_conv", "margin", "growth"])
    P = lambda v: plain(v, c.indian)

    if kind == "growth":
        i = rng.randint(1, 3)
        a, b = rev[i - 1], rev[i]
        true = (b - a) / a * 100
        e = Ex("quarterly_results", "growth_rate", c.fmt, src,
               f"By what percentage did revenue change from {qs[i-1]} to {qs[i]}, {tag(1)}?",
               true, 1, Unit("", "%"), f"({P(b)} - {P(a)}) / {P(a)} x 100 = {P(true)}%", c.indian)
        e.alts["percentage_base"] = ((b - a) / b * 100,
                                     f"divides the change by the {qs[i]} figure instead of the {qs[i-1]} base")
        ea, eb = exp[i - 1], exp[i]
        e.alts["wrong_reference"] = ((eb - ea) / ea * 100,
                                     "uses the Expenses column instead of the Revenue column")
        return e

    if kind == "margin":
        i = rng.randint(0, 3)
        true = (rev[i] - exp[i]) / rev[i] * 100
        e = Ex("quarterly_results", "percentage_share", c.fmt, src,
               f"What was the profit margin (profit as a percentage of revenue) in {qs[i]}, {tag(1)}?",
               true, 1, Unit("", "%"),
               f"({P(rev[i])} - {P(exp[i])}) / {P(rev[i])} x 100 = {P(true)}%", c.indian)
        e.alts["percentage_base"] = ((rev[i] - exp[i]) / exp[i] * 100,
                                     "divides profit by expenses instead of revenue")
        j = rng.choice([k for k in range(4) if k != i])
        e.alts["wrong_reference"] = ((rev[j] - exp[j]) / rev[j] * 100,
                                     f"uses the {qs[j]} row instead of {qs[i]}")
        return e

    # total revenue converted to the bigger unit
    tot = sum(rev)
    true = tot / c.small_to_big
    e = Ex("quarterly_results", "unit_conversion", c.fmt, src,
           f"What was the total revenue for the four quarters in {c.cur} {c.big}, {tag(2)}?",
           true, 2, c.money(c.big),
           f"({' + '.join(P(r) for r in rev)}) / {P(c.small_to_big)} = {P(true)} {c.big}", c.indian)
    e.alts["wrong_reference"] = (sum(exp) / c.small_to_big,
                                 "adds the Expenses column instead of the Revenue column")
    if c.indian:
        e.scales = [(10, "converts lakh to crore by dividing by 10 instead of 100"),
                    (100, "does not convert the lakh total into crore"),
                    (0.1, "divides by 1,000 instead of 100 when converting lakh to crore")]
    else:
        e.scales = [(1000, "does not convert the thousands total into millions"),
                    (10, "divides by 100 instead of 1,000 when converting to millions"),
                    (0.001, "divides by 1,000,000 instead of 1,000")]
    return e


def sales(rng, c):
    n = nrows(rng, 3, 6, 2)
    names = rng.sample(ITEMS, n)
    units = [rng.randint(40, 4000) for _ in range(n)]
    if c.indian:
        price = [rng.randint(120, 9000) for _ in range(n)]
        pdec = 0
    else:
        price = [float(q(rng.uniform(4, 600), 2)) for _ in range(n)]
        pdec = 2
    revs = [u * p for u, p in zip(units, price)]
    hdr = ["Product", "Units sold", f"Unit price ({c.cur})"]
    src = "Monthly sales report:\n" + table(hdr, [
        (names[k], fnum(Decimal(units[k]), 0, c.indian), fnum(q(price[k], pdec), pdec, c.indian)) for k in range(n)])
    P = lambda v: plain(v, c.indian)
    i = rng.randrange(n)
    kind = rng.choice(["share", "revenue", "conv"])

    if kind == "share":
        tot = sum(revs)
        true = revs[i] / tot * 100
        e = Ex("sales_table", "percentage_share", c.fmt, src,
               f"What share of total sales revenue came from {names[i]}, {tag(1)}?",
               true, 1, Unit("", "%"),
               f"{names[i]} revenue {P(units[i])} x {P(price[i])} = {P(revs[i])}, total revenue across all products (units x price, summed) = {P(tot)}, and {P(revs[i])} / {P(tot)} x 100 = {P(true)}%", c.indian)
        e.alts["percentage_base"] = (revs[i] / (tot - revs[i]) * 100,
                                     f"divides by the revenue of the other products instead of total revenue")
        e.alts["wrong_reference"] = (units[i] / sum(units) * 100,
                                     "uses units sold instead of revenue")
        return e

    if kind == "revenue":
        true = revs[i]
        j = rng.choice([k for k in range(n) if k != i])
        e = Ex("sales_table", "total", c.fmt, src,
               f"What was the sales revenue from {names[i]}?",
               true, pdec, c.money(),
               f"{P(units[i])} x {P(price[i])} = {P(true)}", c.indian)
        e.alts["wrong_reference"] = (units[i] * price[j],
                                     f"multiplies by the unit price of {names[j]} instead of {names[i]}")
        return e

    tot = sum(revs)
    if c.indian:
        true = tot / 1e5
        e = Ex("sales_table", "unit_conversion", c.fmt, src,
               f"What was the total sales revenue in Rs lakh, {tag(2)}?",
               true, 2, Unit("Rs ", " lakh"),
               f"total revenue {P(tot)} / 1,00,000 = {P(true)} lakh", True)
        e.scales = [(0.1, "reports the value in millions but labels it lakh (1 million = 10 lakh)"),
                    (10, "treats 1 lakh as 10,000"),
                    (100, "divides by 1,000 instead of 1,00,000")]
    else:
        true = tot / 1000
        e = Ex("sales_table", "unit_conversion", c.fmt, src,
               f"What was the total sales revenue in {c.cur} thousand, {tag(2)}?",
               true, 2, Unit(f"{c.cur} ", " thousand"),
               f"total revenue {P(tot)} / 1,000 = {P(true)} thousand", False)
        e.scales = [(0.001, "reports the value in millions but labels it thousand"),
                    (10, "divides by 100 instead of 1,000"),
                    (0.1, "divides by 10,000 instead of 1,000")]
    j = rng.choice([k for k in range(n) if k != i])
    alt = tot - revs[j] + units[j] * price[i]
    e.alts["wrong_reference"] = (alt / (1e5 if c.indian else 1000),
                                 f"uses the unit price of {names[i]} for {names[j]}")
    return e


def budget(rng, c):
    n = nrows(rng, 4, 6, 2)
    heads = rng.sample(HEADS, n)
    bud = [r1(rng, 5, 400) for _ in range(n)]
    act = [float(q(b * rng.uniform(0.8, 1.22), 1)) for b in bud]
    prev = [float(q(b * rng.uniform(0.8, 1.15), 1)) for b in bud]
    sc = c.small
    yr = rng.choice(["2025-26", "2026-27"]) if c.indian else rng.choice(["2025", "2026"])
    hdr = ["Head", f"Budget {yr} ({c.cur} {sc})", f"Actual {yr} ({c.cur} {sc})", f"Previous-year actual ({c.cur} {sc})"]
    src = f"Department budget, {yr}:\n" + table(hdr, [
        (heads[k], fnum(q(bud[k], 1), 1, c.indian), fnum(q(act[k], 1), 1, c.indian), fnum(q(prev[k], 1), 1, c.indian))
        for k in range(n)])
    P = lambda v: plain(v, c.indian)
    kind = rng.choice(["variance", "diff", "diff_conv"])

    if kind == "variance":
        i = rng.randrange(n)
        true = (act[i] - bud[i]) / bud[i] * 100
        e = Ex("budget", "growth_rate", c.fmt, src,
               f"What is the percentage variance of actual spending from budget for {heads[i]} "
               f"(actual minus budget, as a percentage of budget), {tag(1)}?",
               true, 1, Unit("", "%"), f"({P(act[i])} - {P(bud[i])}) / {P(bud[i])} x 100 = {P(true)}%", c.indian)
        e.alts["percentage_base"] = ((act[i] - bud[i]) / act[i] * 100,
                                     "divides the variance by the actual amount instead of the budget")
        j = rng.choice([k for k in range(n) if k != i])
        e.alts["wrong_reference"] = ((act[j] - bud[j]) / bud[j] * 100,
                                     f"uses the {heads[j]} row instead of {heads[i]}")
        return e

    sb, sa, sp = sum(bud), sum(act), sum(prev)
    over = sa > sb
    direction = "above" if over else "below"
    comp = (f"budget total {' + '.join(P(b) for b in bud)} = {P(sb)} and actual total "
            f"{' + '.join(P(a) for a in act)} = {P(sa)}, so the gap is |{P(sb)} - {P(sa)}|")
    if kind == "diff":
        true = abs(sb - sa)
        e = Ex("budget", "difference", c.fmt, src,
               f"By how much was total actual spending in {yr} {direction} the total budget, in {c.cur} {sc}?",
               true, 1, c.money(sc), f"{comp} = {P(true)} {sc}", c.indian)
        e.alts["wrong_reference"] = (abs(sb - sp), "uses the previous-year actual column instead of this year's actual")
        return e

    true = abs(sb - sa) / c.small_to_big
    e = Ex("budget", "unit_conversion", c.fmt, src,
           f"By how much was total actual spending in {yr} {direction} the total budget, expressed in "
           f"{c.cur} {c.big} and {tag(3)}?",
           true, 3, c.money(c.big), f"{comp} = {P(abs(sb - sa))} {sc}, and {P(abs(sb - sa))} / {P(c.small_to_big)} = {P(true)} {c.big}", c.indian)
    e.alts["wrong_reference"] = (abs(sb - sp) / c.small_to_big,
                                 "uses the previous-year actual column instead of this year's actual")
    if c.indian:
        e.scales = [(10, "divides by 10 instead of 100 when converting lakh to crore"),
                    (100, "does not convert lakh into crore")]
    else:
        e.scales = [(1000, "does not convert thousands into millions"),
                    (10, "divides by 100 instead of 1,000")]
    return e


def invoice(rng, c):
    n = nrows(rng, 3, 5, 2)
    names = rng.sample(ITEMS, n)
    qty = [rng.randint(1, 60) for _ in range(n)]
    if c.indian:
        rate = [float(q(rng.uniform(80, 15000), rng.choice([0, 2]))) for _ in range(n)]
        taxes = [rng.choice([5, 12, 18, 28]) for _ in range(n)]
        taxname = "GST"
    else:
        rate = [float(q(rng.uniform(3, 900), 2)) for _ in range(n)]
        taxes = [rng.choice([5, 7, 10, 20]) for _ in range(n)]
        taxname = rng.choice(["Sales tax", "VAT"])
    tn = "sales tax" if taxname == "Sales tax" else taxname
    amt = [qq * r for qq, r in zip(qty, rate)]
    tax = [a * t / 100 for a, t in zip(amt, taxes)]
    hdr = ["Item", "Qty", f"Rate ({c.cur})", f"{taxname} rate (%)"]
    src = f"Invoice No. {rng.randint(1000, 9999)}:\n" + table(hdr, [
        (names[k], qty[k], fnum(q(rate[k], 2), 2, c.indian), taxes[k]) for k in range(n)])
    P = lambda v: plain(v, c.indian)
    kind = rng.choice(["total", "item_tax", "eff_rate"])

    if kind == "total":
        true = sum(amt) + sum(tax)
        e = Ex("invoice_tax", "total", c.fmt, src,
               f"What is the total amount payable including {tn}, {tag(2)}?",
               true, 2, c.money(),
               f"subtotal {' + '.join(f'{qty[k]} x {P(rate[k])}' for k in range(n))} = {P(sum(amt))}, {tn} "
               f"{' + '.join(f'{P(amt[k])} x {taxes[k]}%' for k in range(n))} = {P(sum(tax))}, and {P(sum(amt))} + {P(sum(tax))} = {P(true)}", c.indian)
        e.alts["wrong_reference"] = (sum(amt) * (1 + taxes[0] / 100),
                                     f"applies the {names[0]} rate of {taxes[0]}% to every line instead of each item's own rate")
        return e

    if kind == "item_tax":
        i = rng.randrange(n)
        j = rng.choice([k for k in range(n) if k != i])
        true = tax[i]
        e = Ex("invoice_tax", "total", c.fmt, src,
               f"How much {tn} is charged on the {names[i]} line, {tag(2)}?",
               true, 2, c.money(),
               f"{qty[i]} x {P(rate[i])} x {taxes[i]}% = {P(true)}", c.indian)
        e.alts["wrong_reference"] = (amt[i] * taxes[j] / 100,
                                     f"applies the {taxes[j]}% rate of {names[j]} instead of {taxes[i]}%")
        return e

    true = sum(tax) / sum(amt) * 100
    e = Ex("invoice_tax", "percentage_share", c.fmt, src,
           f"What is the effective {tn} rate on this invoice (total {tn} as a percentage of the "
           f"pre-tax subtotal), {tag(2)}?",
           true, 2, Unit("", "%"), f"subtotal {' + '.join(f'{qty[k]} x {P(rate[k])}' for k in range(n))} = {P(sum(amt))} and total {tn} "
           f"{' + '.join(f'{P(amt[k])} x {taxes[k]}%' for k in range(n))} = {P(sum(tax))}, and {P(sum(tax))} / {P(sum(amt))} x 100 = {P(true)}%", c.indian)
    e.alts["percentage_base"] = (sum(tax) / (sum(amt) + sum(tax)) * 100,
                                 "divides by the tax-inclusive total instead of the pre-tax subtotal")
    return e


def emi_calc(P_, annual, months):
    r = annual / 12 / 100
    f = (1 + r) ** months
    return P_ * r * f / (f - 1)


def loan(rng, c):
    n = nrows(rng, 3, 4, 2)
    ids = [f"L-{rng.randint(100, 999)}" for _ in range(n)]
    if c.indian:
        prin = [rng.randint(2, 80) * 50000 for _ in range(n)]
    else:
        prin = [rng.randint(2, 120) * 500 for _ in range(n)]
    rates = [float(q(rng.uniform(6, 16), rng.choice([1, 2]))) for _ in range(n)]
    while len(set(rates)) < n:
        rates = [float(q(rng.uniform(6, 16), 1)) for _ in range(n)]
    years = [rng.randint(1, 7) for _ in range(n)]
    P = lambda v: plain(v, c.indian)
    kind = rng.choice(["simple", "emi", "simple_conv"])
    i = rng.randrange(n)
    j = rng.choice([k for k in range(n) if k != i])

    if kind == "simple_conv":
        # principal shown in lakh / thousand, answer asked in base currency
        div = 1e5 if c.indian else 1000
        hdr = ["Loan ID", f"Principal ({c.cur} {c.small})", "Annual interest rate (%)", "Tenure (years)"]
        src = "Loan book (simple interest):\n" + table(hdr, [
            (ids[k], plain(prin[k] / div, c.indian), rates[k], years[k]) for k in range(n)])
        true = prin[i] * rates[i] / 100 * years[i]
        e = Ex("loan_interest", "unit_conversion", c.fmt, src,
               f"What is the total simple interest payable on loan {ids[i]} over its tenure, in {c.cur} "
               f"(not {c.small}), {tag(0)}?",
               true, 0, c.money(),
               f"{P(prin[i] / div)} {c.small} = {P(prin[i])}; {P(prin[i])} x {rates[i]}% x {years[i]} = {P(true)}", c.indian)
        e.scales = ([(0.1, "treats 1 lakh as 10,000 instead of 1,00,000"),
                     (10, "treats 1 lakh as 10,00,000")] if c.indian else
                    [(0.001, "leaves the principal in thousands"),
                     (0.1, "treats 1 thousand as 100")])
        e.alts["wrong_reference"] = (prin[i] * rates[j] / 100 * years[i],
                                     f"uses the interest rate of {ids[j]} instead of {ids[i]}")
        e.rounding_ok = False
        return e

    if kind == "simple":
        passage = rng.random() < 0.4
        if passage:
            src = (f"A borrower takes a loan of {c.cur} {fnum(Decimal(prin[i]), 0, c.indian)} at "
                   f"{rates[i]}% simple interest per year for {years[i]} years. A second loan of "
                   f"{c.cur} {fnum(Decimal(prin[j]), 0, c.indian)} carries {rates[j]}% for {years[j]} years.")
            ques = f"What is the total simple interest on the first loan, {tag(2)}?"
            wr = (prin[i] * rates[j] / 100 * years[i], "uses the second loan's interest rate")
        else:
            hdr = ["Loan ID", f"Principal ({c.cur})", "Annual interest rate (%)", "Tenure (years)"]
            src = "Loan book (simple interest):\n" + table(hdr, [
                (ids[k], fnum(Decimal(prin[k]), 0, c.indian), rates[k], years[k]) for k in range(n)])
            ques = f"What is the total simple interest payable on loan {ids[i]} over its tenure, {tag(2)}?"
            wr = (prin[i] * rates[j] / 100 * years[i], f"uses the interest rate of {ids[j]} instead of {ids[i]}")
        true = prin[i] * rates[i] / 100 * years[i]
        e = Ex("loan_interest", "total", c.fmt, src, ques, true, 2, c.money(),
               f"{P(prin[i])} x {rates[i]}% x {years[i]} = {P(true)}", c.indian)
        e.alts["wrong_reference"] = wr
        return e

    months = [y * 12 for y in years]
    hdr = ["Loan ID", f"Principal ({c.cur})", "Annual interest rate (%)", "Tenure (months)"]
    src = "Reducing-balance loans (monthly EMI):\n" + table(hdr, [
        (ids[k], fnum(Decimal(prin[k]), 0, c.indian), rates[k], months[k]) for k in range(n)])
    true = emi_calc(prin[i], rates[i], months[i])
    e = Ex("loan_interest", "ratio", c.fmt, src,
           f"What is the monthly EMI for loan {ids[i]}, {tag(2)}?",
           true, 2, c.money(),
           f"EMI = P x r x (1+r)^n / ((1+r)^n - 1) with P = {P(prin[i])}, r = {rates[i]}/12/100, n = {months[i]}, "
           f"so EMI = {P(true)}", c.indian)
    e.alts["wrong_reference"] = (emi_calc(prin[i], rates[j], months[i]),
                                 f"uses the interest rate of {ids[j]} instead of {ids[i]}")
    return e


def census(rng, c):
    n = nrows(rng, 4, 6, 2)
    regs = rng.sample(REGIONS, n)
    p1 = [r1(rng, 3, 90) for _ in range(n)]
    p2 = [float(q(p * rng.uniform(0.95, 1.3), 1)) for p in p1]
    hh = [float(q(p * rng.uniform(0.2, 0.3), 2)) for p in p2]
    sc = "lakh" if c.indian else "thousand"
    hdr = ["Region", f"Population 2011 ({sc})", f"Population 2021 ({sc})", f"Households 2021 ({sc})"]
    src = "Survey summary:\n" + table(hdr, [
        (regs[k], fnum(q(p1[k], 1), 1), fnum(q(p2[k], 1), 1), fnum(q(hh[k], 2), 2)) for k in range(n)])
    P = lambda v: plain(v)
    i = rng.randrange(n)
    j = rng.choice([k for k in range(n) if k != i])
    kind = rng.choice(["growth", "share", "hh", "conv"])

    if kind == "growth":
        true = (p2[i] - p1[i]) / p1[i] * 100
        e = Ex("census_survey", "growth_rate", c.fmt, src,
               f"By what percentage did the population of {regs[i]} grow from 2011 to 2021, {tag(1)}?",
               true, 1, Unit("", "%"), f"({P(p2[i])} - {P(p1[i])}) / {P(p1[i])} x 100 = {P(true)}%")
        e.alts["percentage_base"] = ((p2[i] - p1[i]) / p2[i] * 100, "divides the increase by the 2021 population instead of the 2011 base")
        e.alts["wrong_reference"] = ((p2[j] - p1[j]) / p1[j] * 100, f"uses the {regs[j]} row instead of {regs[i]}")
        return e
    if kind == "share":
        tot = sum(p2)
        true = p2[i] / tot * 100
        e = Ex("census_survey", "percentage_share", c.fmt, src,
               f"What percentage of the total 2021 population lives in {regs[i]}, {tag(1)}?",
               true, 1, Unit("", "%"), f"total 2021 population {' + '.join(P(p) for p in p2)} = {P(tot)}, and {P(p2[i])} / {P(tot)} x 100 = {P(true)}%")
        e.alts["percentage_base"] = (p2[i] / (tot - p2[i]) * 100, "divides by the population of the other regions instead of the total")
        e.alts["wrong_reference"] = (p1[i] / sum(p1) * 100, "uses the 2011 column instead of 2021")
        return e
    if kind == "hh":
        true = p2[i] / hh[i]
        e = Ex("census_survey", "average", c.fmt, src,
               f"What is the average household size in {regs[i]} in 2021 (persons per household), {tag(2)}?",
               true, 2, Unit("", " persons"), f"{P(p2[i])} / {P(hh[i])} = {P(true)}")
        e.alts["wrong_reference"] = (p1[i] / hh[i], "divides the 2011 population instead of the 2021 population")
        return e
    tot = sum(p2)
    if c.indian:
        true = tot / 10
        e = Ex("census_survey", "unit_conversion", c.fmt, src,
               f"What is the total 2021 population of all regions in million, {tag(2)}?",
               true, 2, Unit("", " million"), f"1 million = 10 lakh, and ({' + '.join(P(p) for p in p2)}) / 10 = {P(true)} million", True)
        e.scales = [(10, "reports the lakh total as millions without converting"),
                    (0.1, "divides by 100 instead of 10 (1 million = 10 lakh)")]
    else:
        true = tot / 1000
        e = Ex("census_survey", "unit_conversion", c.fmt, src,
               f"What is the total 2021 population of all regions in million, {tag(3)}?",
               true, 3, Unit("", " million"), f"({' + '.join(P(p) for p in p2)}) / 1,000 = {P(true)} million")
        e.scales = [(1000, "reports the thousands total as millions without converting"),
                    (10, "divides by 100 instead of 1,000")]
    e.alts["wrong_reference"] = (sum(p1) / (10 if c.indian else 1000), "adds the 2011 column instead of 2021")
    return e


def lab(rng, c):
    n = nrows(rng, 4, 7, 3)
    (a1, u), (a2, _) = rng.sample(ANALYTES, 2)
    v1 = [r1(rng, 0.5, 60, 2) for _ in range(n)]
    v2 = [r1(rng, 0.5, 60, 2) for _ in range(n)]
    ids = [f"S{k+1}" for k in range(n)]
    src = "Water-quality lab results:\n" + table(["Sample", f"{a1} ({u})", f"{a2} ({u})"],
                                                 [(ids[k], f"{v1[k]:.2f}", f"{v2[k]:.2f}") for k in range(n)])
    P = lambda v: plain(v)
    kind = rng.choice(["mean", "range", "conv", "change"])
    c.fmt = "international"

    if kind == "mean":
        true = sum(v1) / n
        e = Ex("lab_measurements", "average", "international", src,
               f"What is the mean {a1} concentration across all samples, {tag(2)}?",
               true, 2, Unit("", f" {u}"), f"({' + '.join(P(v) for v in v1)}) / {n} = {P(true)} {u}")
        e.alts["wrong_reference"] = (sum(v2) / n, f"averages the {a2} column instead of {a1}")
        return e
    if kind == "range":
        true = max(v1) - min(v1)
        e = Ex("lab_measurements", "difference", "international", src,
               f"What is the difference between the highest and lowest {a1} readings?",
               true, 2, Unit("", f" {u}"), f"{P(max(v1))} - {P(min(v1))} = {P(true)} {u}")
        e.alts["wrong_reference"] = (max(v2) - min(v2), f"uses the {a2} column instead of {a1}")
        return e
    if kind == "change":
        i, j = sorted(rng.sample(range(n), 2))
        true = (v1[j] - v1[i]) / v1[i] * 100
        e = Ex("lab_measurements", "growth_rate", "international", src,
               f"By what percentage is the {a1} reading of {ids[j]} higher or lower than that of {ids[i]}, {tag(1)}?",
               true, 1, Unit("", "%"), f"({P(v1[j])} - {P(v1[i])}) / {P(v1[i])} x 100 = {P(true)}%")
        e.alts["percentage_base"] = ((v1[j] - v1[i]) / v1[j] * 100, f"divides the difference by the {ids[j]} reading instead of {ids[i]}")
        e.alts["wrong_reference"] = ((v2[j] - v2[i]) / v2[i] * 100, f"uses the {a2} column instead of {a1}")
        return e
    true = sum(v1) / n * 1000
    e = Ex("lab_measurements", "unit_conversion", "international", src,
           f"What is the mean {a1} concentration expressed in micrograms per litre (ug/L), {tag(1)}?",
           true, 1, Unit("", " ug/L"), f"mean ({' + '.join(P(v) for v in v1)}) / {n} = {P(sum(v1) / n)} mg/L, and {P(sum(v1) / n)} x 1,000 = {P(true)} ug/L")
    e.scales = [(0.1, "multiplies by 100 instead of 1,000"),
                (0.001, "leaves the value in mg/L"),
                (1000, "multiplies by 1,000,000 instead of 1,000")]
    e.alts["wrong_reference"] = (sum(v2) / n * 1000, f"averages the {a2} column instead of {a1}")
    return e


TEMPLATES = [quarterly, sales, budget, invoice, loan, census, lab]



# --------------------------------------------------------------------------
# v3: varied presentation of the same source (numbers are never changed)
# --------------------------------------------------------------------------

TIME_SERIES = {"quarterly_results"}


def _split_source(src):
    """Return (lines before the table, header, rows, lines after) for a markdown-table source."""
    lines = src.split("\n")
    t = [i for i, l in enumerate(lines) if l.startswith("|")]
    if not t:
        return None
    pre, post = lines[:t[0]], lines[t[-1] + 1:]
    cells = [[c.strip() for c in lines[i].strip("|").split("|")] for i in t if not lines[i].startswith("|---")]
    return pre, cells[0], cells[1:], post


def _render(header, rows, fmt):
    if fmt == "tsv":
        return "\n".join("\t".join(r) for r in [header] + rows)
    if fmt == "spaced":
        w = [max(len(r[j]) for r in [header] + rows) for j in range(len(header))]
        return "\n".join("   ".join(c.ljust(w[j]) for j, c in enumerate(r)).rstrip() for r in [header] + rows)
    return table(header, rows)


def restyle(e, rng):
    parts = _split_source(e.source)
    if parts is None:
        e.source = re.sub(r"\b1 years\b", "1 year", e.source)
        return
    pre, header, rows, post = parts
    title = [l for l in pre if l.strip()]
    # move a unit shared by every numeric column into a note, e.g. "All figures in Rs lakh"
    units = {h[h.rfind("(") + 1:-1] for h in header[1:] if h.endswith(")") and "(" in h}
    note = []
    if len(units) == 1 and all(h.endswith(")") for h in header[1:]) and rng.random() < 0.3:
        u = units.pop()
        if "%" not in u:
            header = [header[0]] + [h[:h.rfind("(")].strip() for h in header[1:]]
            note = [rng.choice([f"All figures in {u}.", f"(Figures in {u})", f"Unit: {u}"])]
    # reorder columns (keep the label column first) and, for non-time tables, rows
    if len(header) >= 3 and rng.random() < 0.3:
        order = [0] + rng.sample(range(1, len(header)), len(header) - 1)
        header = [header[j] for j in order]
        rows = [[r[j] for j in order] for r in rows]
    if e.doc_type not in TIME_SERIES and len(rows) >= 2 and rng.random() < 0.3:
        rows = rng.sample(rows, len(rows))
    # transpose: the label column becomes the header row
    if len(rows) <= 7 and rng.random() < 0.25:
        header, rows = [header[0]] + [r[0] for r in rows], [[header[j]] + [r[j] for r in rows] for j in range(1, len(header))]
        header[0] = ""
    # a short table can become a passage of sentences
    body = None
    if len(rows) <= 4 and len(header) <= 4 and header[0] != "" and rng.random() < 0.15:
        sents = []
        for r in rows:
            bits = []
            for j in range(1, len(header)):
                h, v = header[j], r[j]
                name, u = (h[:h.rfind("(")].strip(), h[h.rfind("(") + 1:-1]) if h.endswith(")") and "(" in h else (h, "")
                name = name[:1].lower() + name[1:] if name[1:2].islower() else name
                if u == "%":
                    bits.append(f"{name.replace(' rate', ' rate').strip()} {v}%")
                elif u.split(" ")[0] in ("Rs", "USD", "EUR"):
                    cur, scale = u.split(" ")[0], " ".join(u.split(" ")[1:])
                    bits.append(f"{name} {cur} {v}" + (f" {scale}" if scale else ""))
                elif u:
                    bits.append(f"{name} {v} {u[:-1] if v == '1' and u in ('years', 'months') else u}")
                else:
                    bits.append(f"{name} {v}")
            sents.append(f"{r[0]}: " + ", ".join(bits) + ".")
        body = " ".join(sents)
    if body is None:
        body = _render(header, rows, rng.choices(["md", "tsv", "spaced"], [0.7, 0.15, 0.15])[0])
    # the title line is sometimes left out, as when a table is pasted on its own
    keep_title = title and rng.random() < 0.6
    e.source = "\n".join((title if keep_title else []) + note + [body] + [l for l in post if l.strip()])

# --------------------------------------------------------------------------
# Error injection
# --------------------------------------------------------------------------

def same(e, a, b):
    return q(a, e.dec) == q(b, e.dec)


def inject(e, etype, rng):
    """Return (claim_value_or_None, claim_display, reason) or None if not possible."""
    T = e.true
    if etype == "percentage_base" or etype == "wrong_reference":
        if etype not in e.alts:
            return None
        v, why = e.alts[etype]
        if same(e, v, T):
            return None
        return v, e.show(v), why

    if etype == "unit_scale":
        if not e.scales:
            return None
        f, why = rng.choice(e.scales)      # claim = true value x f
        v = T * f
        if same(e, v, T) or abs(v) < 10 ** -e.dec:
            return None
        shown = float(q(v, e.dec))
        if shown == 0 or float(q(T, e.dec)) == 0 or abs(shown / float(q(T, e.dec)) / f - 1) > 0.01:
            return None
        return v, e.show(v), why

    if etype == "rounding":
        if not e.rounding_ok:
            return None
        trunc = q(T, e.dec, ROUND_DOWN)
        if trunc != q(T, e.dec):
            return float(trunc), e.unit.show(trunc, e.dec, e.indian), \
                f"truncates {plain(T, e.indian)} instead of rounding it ({tag(e.dec)} gives {e.show(T)})"
        # round to one fewer decimal place
        d2 = q(T, e.dec - 1)
        if q(float(d2), e.dec) != q(T, e.dec):
            return float(d2), e.unit.show(d2, e.dec - 1, e.indian), \
                f"is rounded to {['the nearest whole number', 'one decimal place', 'two decimal places'][e.dec - 1]} instead of {['', 'one decimal place', 'two decimal places', 'three decimal places'][e.dec]}"
        return None

    if etype == "arithmetic":
        mag = abs(T)
        if mag == 0:
            return None
        k = int(Decimal(repr(mag)).adjusted())
        if STYLE == "v3":
            slip = rng.choice(["large", "small", "digit"])
            if slip == "digit":
                # one digit of the correct value is off by one (a carry or copying slip)
                d = q(T, e.dec)
                s_ = format(abs(d), "f")
                pos = [i for i, ch in enumerate(s_) if ch.isdigit()][:-1]   # never only the last digit
                if not pos:
                    return None
                for _ in range(20):
                    i = rng.choice(pos)
                    nd = int(s_[i]) + rng.choice([-1, 1])
                    if not 0 <= nd <= 9 or (i == pos[0] and nd == 0 and len(pos) > 1 and s_[i + 1:i + 2] != "."):
                        continue
                    d2 = Decimal(s_[:i] + str(nd) + s_[i + 1:]) * (-1 if d < 0 else 1)
                    v = float(d2)
                    if (T > 0) == (v > 0) and not same(e, v, T):
                        return v, e.show(v), f"is off by {e.show(abs(v - T)).strip()} because of a calculation slip"
                return None
            levels = [k - 1, k - 1, k - 2] if slip == "large" else [k - 2, k - 3, k - 3]
        else:
            levels = [k - 1, k - 1, k - 2]
        for _ in range(20):
            step = 10 ** rng.choice(levels) * rng.choice([1, 2, 3, 5])
            # v3: a slip must be at least 3 units of the last decimal place, so it cannot pass for rounding
            step = max(step, (3 if STYLE == "v3" else 1) * 10 ** -e.dec)
            v = T + rng.choice([-1, 1]) * step
            if (T > 0) == (v > 0) and not same(e, v, T):
                return v, e.show(v), f"is off by {e.show(abs(v - T)).strip()} because of a calculation slip"
        return None

    if etype == "digit_transposition":
        d = q(T, e.dec)
        s = format(abs(d), "f")
        digits = [ch for ch in s if ch.isdigit()]
        pairs = [k for k in range(len(digits) - 1) if digits[k] != digits[k + 1] and not (k == 0 and digits[1] == "0")]
        if not pairs:
            return None
        k = rng.choice(pairs)
        digits[k], digits[k + 1] = digits[k + 1], digits[k]
        it = iter(digits)
        s2 = "".join(next(it) if ch.isdigit() else ch for ch in s)
        d2 = Decimal(s2) * (-1 if d < 0 else 1)
        return float(d2), e.unit.show(d2, e.dec, e.indian), \
            f"swaps two adjacent digits of the correct value {e.show(T)}"
    return None


def build_row(e, etype, claim):
    T = e.show(e.true)
    prompt = f"SOURCE:\n{e.source}\n\nQUESTION: {e.question}\nCLAIMED ANSWER: {claim[1] if claim else T}"
    # Reasoning first, decision last: the model recomputes before it commits to a verdict.
    if etype == "none":
        expl = f"Recomputing, {e.steps}, which gives {T}. The claimed {T} matches this value."
        verdict = "CORRECT"
    else:
        expl = f"Recomputing, {e.steps}, which gives {T}. The claimed {claim[1]} does not match: it {claim[2]}."
        verdict = "INCORRECT"
    completion = f"EXPLANATION: {expl}\nCORRECT_VALUE: {T}\nVERDICT: {verdict}\nERROR_TYPE: {etype}"
    return prompt, completion


def generate(n, seed, exclude=frozenset(), p_correct=0.4, p_indian=0.3):
    rng = random.Random(seed)
    n_correct = round(n * p_correct)
    per = (n - n_correct) // len(ERROR_TYPES)
    labels = ["none"] * n_correct + [t for t in ERROR_TYPES for _ in range(per)]
    labels += ["none"] * (n - len(labels))
    rng.shuffle(labels)
    out, seen = [], set(exclude)
    for lab_ in labels:
        while True:
            tpl = rng.choice(TEMPLATES)
            c = Ctx(rng, rng.random() < p_indian)
            e = tpl(rng, c)
            if STYLE == "v3":
                restyle(e, rng)
            claim = None
            if lab_ != "none":
                claim = inject(e, lab_, rng)
                if claim is None:
                    continue
            prompt, completion = build_row(e, lab_, claim)
            if prompt in seen:
                continue
            seen.add(prompt)
            out.append(dict(prompt=prompt, completion=completion, error_type=lab_,
                            verdict="CORRECT" if lab_ == "none" else "INCORRECT",
                            doc_type=e.doc_type, question_type=e.question_type,
                            number_format=e.number_format))
            break
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", action="append", default=[],
                    help="CSV whose prompts must not be repeated (e.g. a test set); can be given more than once")
    ap.add_argument("--style", choices=["v2", "v3"], default="v2",
                    help="v3: varied table layouts, smaller tables, more varied arithmetic slips")
    a = ap.parse_args()
    STYLE = a.style
    excl = set()
    for path in a.exclude:
        with open(path, newline="", encoding="utf-8") as f:
            excl |= {r["prompt"] for r in csv.DictReader(f)}
    rows = generate(a.rows, a.seed, frozenset(excl))
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out}")
