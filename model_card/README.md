---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Base
library_name: peft
language:
- en
pipeline_tag: text-generation
tags:
- lora
- peft
- qwen3
- fact-checking
- numeric-reasoning
- finance
- verification
- adaption
- autoscientist
---

# Numeric Fact-Checker (Qwen3-4B LoRA, v3)

A compact 4B model that **checks a numeric claim against a source table or passage**; it runs on a single
free GPU. Given the source,
a question and a claimed answer, it recomputes the figure, says whether the claim is right, names
the type of mistake if it is wrong, and gives the correct value.

It is built for the errors that slip into financial reports, government statistics, invoices and
AI-generated documents: calculation slips, percentages on the wrong base, bad rounding, lakh/crore vs
million confusion, values read from the wrong row or column, and swapped digits.

- **Base model:** [Qwen/Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base)
- **Adapter:** LoRA (r = 64, alpha = 128), trained with Adaption's AutoScientist
- **Code, data and evaluation:** https://github.com/Padmini-Matam/numeric-fact-checker
- **Also on Kaggle:** https://www.kaggle.com/models/padminimatam/numeric-fact-checker-qwen3-4b
- **Author:** Matam Padmini, built for the Adaption *Adaptive Intelligence Challenge* (Dec 2026)

## Results

Three test sets, none used in training. The base model got the task instructions **and three worked
examples**; the fine-tuned models got only the bare question. Greedy decoding; every answer scored
automatically by `eval_core.py`.

![Results](https://huggingface.co/Padmini1/adaption_numeric_fact_checker_v3_augm/resolve/main/results.png)

| Test set | Metric | Qwen3-4B-Base | v2 | **v3 (this model)** |
|---|---|---|---|---|
| **Generated** (600 claims) | Verdict accuracy | 71.5% | 85.8% | **87.0%** |
| | Error-type accuracy | 32.8% | 55.6% | **74.7%** |
| | Corrected-value accuracy | 48.7% | 65.3% | **70.0%** |
| | False alarms ↓ | 35.0% | 16.7% | **14.6%** |
| | Misses ↓ | 24.2% | 12.5% | **11.9%** |
| **New layouts** (600 claims) | Verdict accuracy | 80.0% | 85.8% | **89.8%** |
| | Error-type accuracy | 36.9% | 55.3% | **73.9%** |
| | Corrected-value accuracy | 57.2% | 65.0% | **70.7%** |
| | False alarms ↓ | 22.9% | 18.3% | **12.1%** |
| | Misses ↓ | 17.8% | 11.4% | **8.9%** |
| **Real-world** (26 claims) | Verdict accuracy | 80.8% | **88.5%** | **88.5%** |
| | Error-type accuracy | 42.9% | 57.1% | **64.3%** |
| | Corrected-value accuracy | 73.1% | 65.4% | **76.9%** |
| | False alarms ↓ | 8.3% | 16.7% | **0.0%** |
| | Misses ↓ | 28.6% | **7.1%** | 21.4% |

- **Generated:** 600 claims in the training style. **New layouts:** 600 claims with tables that are
  tab-separated, space-aligned, transposed, written as passages, with titles dropped or units moved to a note.
- **Real-world:** 26 claims written by hand from published tables and press notes (CAG, RBI, PIB/MoSPI,
  Economic Survey, PRS, Delhi DES), with mistakes added by hand. Small, so read it as a sanity check.

**Is the gain real?** Paired exact McNemar tests on the same rows:

| Comparison | Verdict | Error type | Corrected value |
|---|---|---|---|
| v3 vs base, generated | +15.5 pts, p ≈ 9 × 10⁻¹⁵ | +41.9 pts, p ≈ 2 × 10⁻³¹ | +21.3 pts, p ≈ 4 × 10⁻²⁶ |
| v3 vs base, new layouts | +9.8 pts, p ≈ 3 × 10⁻⁸ | +37.0 pts, p ≈ 3 × 10⁻²⁶ | +13.5 pts, p ≈ 4 × 10⁻¹² |
| v3 vs v2, generated | +1.2 pts, p = 0.44 (not significant) | +19.1 pts, p ≈ 1 × 10⁻¹³ | +4.7 pts, p = 0.002 |
| v3 vs v2, new layouts | +4.0 pts, p = 0.003 | +18.6 pts, p ≈ 2 × 10⁻¹¹ | +5.7 pts, p ≈ 2 × 10⁻⁴ |

On the real-world set none of the differences is significant (26 claims is too few), but the
direction matches the larger sets.

### With the calculator check (recommended)
The model sets up each calculation well but sometimes writes the wrong result (for example
`(812.9 - 728.6) / 812.9 x 100 = 10.4098%`; the true value is 10.3703%). [`calc_check.py`](https://github.com/Padmini-Matam/numeric-fact-checker/blob/main/calc_check.py)
in the repository re-runs every step of the model's working with exact arithmetic, corrects the answer when a
step slipped, and checks that the verdict agrees with the model's own correct value. It uses only the prompt
and the model's output, never an answer key.

![v3 alone vs v3 + calculator check](https://huggingface.co/Padmini1/adaption_numeric_fact_checker_v3_augm/resolve/main/calculator_check.png)

| Test set | Verdict | Error type | Corrected value | False alarms ↓ | Misses ↓ |
|---|---|---|---|---|---|
| Generated (600) | 87.0 → **93.0** | 74.7 → **78.3** | 70.0 → **86.7** | 14.6 → **6.2** | 11.9 → **7.5** |
| New layouts (600) | 89.8 → **94.3** | 73.9 → **77.2** | 70.7 → **86.8** | 12.1 → **5.4** | 8.9 → **5.8** |
| Real-world (26) | 88.5 → **96.2** | 64.3 → **71.4** | 76.9 → **92.3** | 0.0 → **0.0** | 21.4 → **7.1** |

On the generated set it fixed 41 verdicts and broke 5 (exact McNemar p ≈ 4 × 10⁻⁸). The check helps the base
model too, but v3 + check still beats base + check on both 600-row sets (verdict p ≈ 2 × 10⁻⁹, error type
p ≈ 8 × 10⁻²⁷). Full tables and limits: `reports/calculator_check.md`.

### By error type, generated test set (base → v3)

| Gold label | n | Verdict acc. | Error-type acc. | Value acc. |
|---|---|---|---|---|
| `none` (claim is correct) | 240 | 65.0 → **85.4** | – | 65.0 → **85.4** |
| `unit_scale` | 60 | 46.7 → **98.3** | 36.7 → **98.3** | 20.0 → **80.0** |
| `rounding` | 60 | 66.7 → **85.0** | 31.7 → **81.7** | 46.7 → **70.0** |
| `percentage_base` | 60 | 95.0 → 91.7 | 83.3 → **85.0** | 46.7 → **50.0** |
| `wrong_reference` | 60 | 85.0 → **90.0** | 16.7 → **78.3** | 38.3 → **48.3** |
| `digit_transposition` | 60 | 75.0 → **81.7** | 0.0 → **53.3** | 45.0 → **58.3** |
| `arithmetic` | 60 | 86.7 → 81.7 | 28.3 → **51.7** | 30.0 → **51.7** |

Strongest on unit and scale errors, including Indian lakh/crore formats. Small arithmetic slips are
still the hardest: the base model flags slightly more of them as wrong, though v3 names them far better.

## How to use

Send the question **without a system prompt**, exactly in this format:

```
SOURCE:
<table or short passage>

QUESTION: <question about a derived figure>
CLAIMED ANSWER: <number with unit>
```

The model replies with its working first and its decision last:

```
EXPLANATION: <recomputation, then whether the claim matches>
CORRECT_VALUE: <number with unit>
VERDICT: CORRECT | INCORRECT
ERROR_TYPE: none | arithmetic | percentage_base | rounding | unit_scale | wrong_reference | digit_transposition
```

```python
# pip install torch transformers peft accelerate
import re, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "Qwen/Qwen3-4B-Base"
ADAPTER = "Padmini1/adaption_numeric_fact_checker_v3_augm"

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(model, ADAPTER).merge_and_unload().eval()

prompt = """SOURCE:
| Quarter | Revenue (Rs lakh) |
|---|---|
| Q2 FY26 | 80 |
| Q3 FY26 | 100 |

QUESTION: By what percentage did revenue change from Q2 FY26 to Q3 FY26, rounded to one decimal place?
CLAIMED ANSWER: 20.0%"""

text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
ids = tok(text, return_tensors="pt").to(model.device)
out = model.generate(**ids, max_new_tokens=400, do_sample=False)
reply = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)

# read the four fields; ignore anything else the model writes around them
fields = {k: (m.group(1).strip() if (m := re.search(rf"{k}\s*:\s*(.+)", reply)) else None)
          for k in ["EXPLANATION", "CORRECT_VALUE", "VERDICT", "ERROR_TYPE"]}
types = ["digit_transposition", "percentage_base", "wrong_reference", "arithmetic", "unit_scale", "rounding", "none"]
fields["ERROR_TYPE"] = next((t for t in types if (fields["ERROR_TYPE"] or "").lower().startswith(t)), fields["ERROR_TYPE"])
print(fields)
# the correct answer is 25.0%: INCORRECT, percentage_base
```

Use greedy decoding and allow about 400 new tokens: long invoice calculations need the room.

To add the calculator check, download [`calc_check.py`](https://github.com/Padmini-Matam/numeric-fact-checker/blob/main/calc_check.py)
and [`eval_core.py`](https://github.com/Padmini-Matam/numeric-fact-checker/blob/main/eval_core.py) from the
repository, then:

```python
from calc_check import verify
checked, info = verify(prompt, reply)   # same four-field text, corrected if the arithmetic slipped
print(checked)
print(info)                             # which check fired, and needs_review for steps it cannot follow
```

## Training data

12,000 synthetic, **verified** examples from a deterministic Python generator (`generator.py --style v3`).
Every source table, question and true value is computed in code, and each incorrect claim contains
exactly one injected error of a known type, so every label is correct by construction. An independent
checker (`verify.py`) re-derives each explanation's arithmetic, checks every operand against the source
in any layout, and checks each error type's signature: **0 problems in 12,000 training rows and in both
600-row test sets.**

- **Labels:** 40% correct claims; 1,200 of each of the six error types
- **Documents:** quarterly results, sales, budgets, invoices with GST/VAT/sales tax, loan interest and EMI,
  census/survey tables, lab measurements
- **Layouts:** 64% markdown tables, 13% tab-separated, 13% space-aligned, 10% passages; transposed tables,
  shuffled rows and columns, units moved to a note, titles dropped; 2 to 7 rows
- **Arithmetic slips:** large, small (at least 3 units of the last digit, so they cannot pass for rounding)
  and single-digit changes
- **Number formats:** 25.8% Indian (Rs, lakh, crore, 12,34,567 grouping); the rest USD/EUR
- **No real companies or people**

AutoScientist added general-purpose rows from its own pool to preserve general abilities; the run used
18,199 rows in total.

### Why not platform-generated data?
Two Adaption data runs were audited row by row before training. *Invent a Dataset*: about 35–40% of
rows had wrong labels, wrong arithmetic or broken format. *Improve Data Quality* on our verified data:
the platform's quality score fell from 8.0 to 5.4, 1,308 verdicts were flipped and error types were
replaced in 99% of rows despite a blueprint forbidding it. Training therefore used the original verified
columns. Details: `reports/adaptive_data_audit.md`.

## Training procedure

Adaption AutoScientist, instruction tuning (SFT), LoRA on all attention and MLP projections
(`q,k,v,o,gate,up,down`):

| Setting | Value |
|---|---|
| LoRA r / alpha / dropout | 64 / 128 / 0.05 |
| Learning rate | 2e-4, cosine schedule, 5% warmup, min LR ratio 0.1 |
| Epochs | 5 |
| Batch size | 8 |
| Weight decay / max grad norm | 0.01 / 1.0 |
| Loss on prompt tokens | no |
| Hardware | 1 × NVIDIA H100 80GB |

### How we got here
- **v1** put `VERDICT` first, so the model decided before doing any arithmetic: 73.8% false alarms.
- **v2** ([`Padmini1/adaption_numeric_fact_checker_v2`](https://huggingface.co/Padmini1/adaption_numeric_fact_checker_v2))
  moved the working first and the decision last: false alarms fell to 16.7%.
- **v3, first attempt** ([`…_v3`](https://huggingface.co/Padmini1/adaption_numeric_fact_checker_v3)) trained at
  the default learning rate of 1e-5 and barely learned the task (format followed 15% of the time). Kept
  public as a record; do not use it.
- **v3 (this model)** used varied layouts, fairer arithmetic slips and 12,000 rows, trained properly.
- **v3 + calculator check** re-runs the model's own arithmetic: verdict accuracy 87.0% → 93.0% with no retraining.

Details: `reports/v1_results.md`, `reports/v3_results.md` and `reports/calculator_check.md` in the repository.

## Limitations

- **Synthetic training data.** Seven document types; tested on 26 real claims only.
- **Arithmetic is the weak spot.** On the real-world set it made its own slip on a growth rate
  (8.34% instead of 9.05%) and then agreed with a wrong claim of 8.3%. The calculator check fixes this case.
- **Comparing differently formatted numbers.** On a real claim of "102198 crore" it computed the right
  answer, wrote it as "1,02,098", and wrongly said the claim matched. The calculator check fixes this case too.
- **Multi-step unit conversions.** It got a lakh crore → crore → rupees conversion wrong (₹383 instead of ₹3,830).
  The calculator check cannot follow this step; it marks the answer "needs review".
- **The calculator check cannot fix a wrong setup** (a wrong row or base). In rare invoice cases where the
  model made two mistakes that cancel out, the check can turn a right verdict wrong (5 of 600).
- **One error per claim.** Claims with several mistakes are out of scope.
- **Stray tokens.** The model sometimes writes a few meaningless tokens before `EXPLANATION:` or after
  `ERROR_TYPE:`. Read the four fields with a regular expression, as in the example above.
- **Not an auditor.** Use it to flag figures for a human to check, not to approve documents.

## Reproducing the evaluation

The repository has all three test sets (`data/`), the scoring code (`eval_core.py`), the Kaggle
notebook that runs every comparison in one go (`kaggle/evaluate_all.ipynb`), every run's predictions and
metrics (`results/`), `scripts/rescore_calculator.py`, which applies the calculator check to every saved
run, and `scripts/reproduce_data.sh`, which rebuilds the training and test files byte for byte.

## License

Apache 2.0, the same license as the base model, Qwen3-4B-Base.
