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

# Numeric Fact-Checker (Qwen3-4B LoRA, v2)

A small model that **checks a numeric claim against a source table or passage**. Given the source,
a question and a claimed answer, it recomputes the figure, says whether the claim is right, names
the type of mistake if it is wrong, and gives the correct value.

It is built for the errors that slip into financial reports, invoices and AI-generated documents:
calculation slips, percentages on the wrong base, bad rounding, lakh/crore vs million confusion,
values read from the wrong row, and swapped digits.

- **Base model:** [Qwen/Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base)
- **Adapter:** LoRA (r = 32, alpha = 64), trained with Adaption's AutoScientist
- **Code, data and evaluation:** https://github.com/Padmini-Matam/numeric-fact-checker
- **Also on Kaggle:** https://www.kaggle.com/models/padminimatam/numeric-fact-checker-qwen3-4b
- **Author:** Matam Padmini — built for the Adaption *Adaptive Intelligence Challenge* (Dec 2026)

## Results

Both models answered the **same 600 held-out claims** (never used in training), with greedy
decoding, and were scored automatically by `eval_core.py`. The baseline was given the task
instructions **and three worked examples**; the fine-tuned model got only the bare question.

![Results](https://huggingface.co/Padmini1/adaption_numeric_fact_checker_v2/resolve/main/results.png)

| Metric | Qwen3-4B-Base (instructions + 3 examples) | **This model** | Change |
|---|---|---|---|
| Verdict accuracy (CORRECT vs INCORRECT) | 71.5% | **85.8%** | +14.3 |
| Error-type accuracy (on incorrect claims) | 32.8% | **55.6%** | +22.8 |
| Corrected-value accuracy | 48.7% | **65.3%** | +16.6 |
| False-alarm rate (correct claims flagged) ↓ | 35.0% | **16.7%** | −18.3 |
| Miss rate (wrong claims accepted) ↓ | 24.2% | **12.5%** | −11.7 |
| Output format followed | 98.8% | **100%** | |

The gain is not noise: on verdicts the model fixed 112 cases the baseline got wrong and broke 26
(exact McNemar test, p ≈ 6 × 10⁻¹⁴); a bootstrap 95% interval for the verdict gain is +10.7 to
+18.0 points.

### By error type (baseline → this model)

| Gold label | n | Verdict acc. | Error-type acc. | Value acc. |
|---|---|---|---|---|
| `none` (claim is correct) | 240 | 65.0 → **83.3** | – | 65.0 → **83.3** |
| `unit_scale` | 60 | 46.7 → **100.0** | 36.7 → **95.0** | 20.0 → **76.7** |
| `rounding` | 60 | 66.7 → **78.3** | 31.7 → **63.3** | 46.7 → **61.7** |
| `wrong_reference` | 60 | 85.0 → **91.7** | 16.7 → **60.0** | 38.3 → **43.3** |
| `digit_transposition` | 60 | 75.0 → **83.3** | 0.0 → **36.7** | 45.0 → **56.7** |
| `percentage_base` | 60 | 95.0 → **98.3** | 83.3 → 50.0 | 46.7 → **48.3** |
| `arithmetic` | 60 | 86.7 → 73.3 | 28.3 → 28.3 | 30.0 → **33.3** |

Strongest on unit and scale errors (including Indian lakh/crore formats). Weakest on small
arithmetic slips, where the verdict is worse than the baseline's; and it names `percentage_base`
less often than the baseline even though it catches 98% of those claims as wrong.

## How to use

Send the question **without a system prompt**, exactly in this format:

```
SOURCE:
<markdown table or short passage>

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
ADAPTER = "Padmini1/adaption_numeric_fact_checker_v2"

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
print(fields)
# expected: CORRECT_VALUE 25.0%, VERDICT INCORRECT, ERROR_TYPE percentage_base
```

Use greedy decoding and allow about 400 new tokens: long invoice calculations need the room.

## Training data

8,000 synthetic, **verified** examples produced by a deterministic Python generator
(`generator.py` in the repo). Every source table, question and true value is computed in code,
and each incorrect claim contains exactly one injected error of a known type, so every label is
correct by construction. An independent checker (`verify.py`) re-derives each explanation's
arithmetic, checks every operand against the source, and checks each error type's signature:
0 problems in 8,000 training and 600 test rows.

- **Labels:** 40% correct claims, 60% incorrect, split evenly across the six error types (800 each)
- **Documents:** quarterly results, sales tables, budgets, invoices with GST/VAT/sales tax, loan
  interest and EMI, census/survey tables, lab measurements (1,004–1,247 rows each)
- **Questions:** unit conversions, growth rates, percentage shares, totals, differences, averages, ratios
- **Number formats:** 25.7% Indian (Rs, lakh, crore, 12,34,567 grouping); the rest USD/EUR with thousand/million
- **No real companies or people**

AutoScientist also added about 3,300 general-purpose rows from its own pool (other domains) to
help preserve general abilities; the training run used 10,878 rows in total.

### Why not platform-generated data?
Two Adaption data runs were audited row by row before training:

- *Invent a Dataset* (1,000 rows): about 35–40% of rows had wrong labels, wrong arithmetic or broken
  format, and the six error types were badly unbalanced (389 arithmetic vs 1 digit swap).
- *Improve Data Quality* on the verified data: the platform's quality score fell from 8.0 to 5.4;
  it relabelled 1,308 verdicts and replaced the error types with generic labels in 99% of rows,
  despite a blueprint forbidding this. Only 33 of 5,000 adapted rows passed every check.

So training used the original verified prompt and completion columns. Full numbers are in
`reports/adaptive_data_audit.md`.

## Training procedure

Adaption AutoScientist, instruction tuning (SFT), LoRA on all attention and MLP projections
(`q,k,v,o,gate,up,down`), chosen by AutoScientist's search:

| Setting | Value |
|---|---|
| LoRA r / alpha / dropout | 32 / 64 / 0 |
| Learning rate | 6e-5, cosine schedule, 10% warmup, min LR ratio 0.1 |
| Epochs | 4 |
| Batch size | 8 |
| Weight decay / max grad norm | 0.01 / 1.0 |
| Loss on prompt tokens | no (`train_on_inputs: false`) |
| Hardware | 1 × NVIDIA H100 80GB |

### What changed from v1
The first version ([`Padmini1/adaption_numeric_fact_checker_verifie`](https://huggingface.co/Padmini1/adaption_numeric_fact_checker_verifie))
put `VERDICT` on the first line, so the model committed to a verdict before doing any arithmetic.
It flagged 73.8% of correct claims as wrong; in 164 of those 177 cases its own working agreed with
the claim. v2 moves the working first and the decision last, and uses 8,000 rows instead of 5,000.
Details: `reports/v1_results.md`.

## Limitations

- **Synthetic, templated data.** Seven document types and around twenty question patterns. The model
  has not been tested on real reports, long documents, scanned tables or multi-step questions.
- **Arithmetic is still the weak spot.** Small calculation slips are caught only 73% of the time, and
  the model's own arithmetic on long sums (e.g. invoices with five lines) can be off.
- **Unfamiliar table layouts.** The model is less reliable on tables shaped differently from its
  training data. In the Kaggle demo it reversed a lakh-to-million conversion on a two-row table with no
  title; on the test set it gets 6 of 10 lakh-to-million conversions right.
- **One error per claim.** Claims with several mistakes, or with no single right answer, are out of scope.
- **Stray tokens.** The model sometimes writes a few meaningless tokens before `EXPLANATION:` or
  after `ERROR_TYPE:`. Read the four fields with a regular expression, as in the example above.
- **Not an auditor.** Use it to flag figures for a human to check, not to approve financial documents.

## Reproducing the evaluation

The repository has the exact test set (`data/test.csv`), the scoring code (`eval_core.py`), the
Colab notebook (`evaluate.ipynb`, free T4 GPU, about 30 minutes per model), and every run's
predictions and metrics in `results/`. A short demo notebook is on Kaggle:
https://www.kaggle.com/models/padminimatam/numeric-fact-checker-qwen3-4b

## License

This adapter is released under Apache 2.0, the same license as the base model, Qwen3-4B-Base.
