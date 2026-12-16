# Receipt → JSON: a fine-tuned 3B model vs. GPT-5.4 mini

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging_Face-TRL_%7C_PEFT-FFD21E?logo=huggingface&logoColor=black)
![Unsloth](https://img.shields.io/badge/Unsloth-QLoRA-1B9E77)
![Llama](https://img.shields.io/badge/Model-Llama--3.2--3B-0467DF?logo=meta&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--5.4_mini-412991?logo=openai&logoColor=white)
![Colab](https://img.shields.io/badge/Colab-T4_GPU-F9AB00?logo=googlecolab&logoColor=white)

![Field F1](https://img.shields.io/badge/Field_F1-92.0%25-brightgreen)
![Valid JSON](https://img.shields.io/badge/Valid_JSON-100%25-brightgreen)
![Totals correct](https://img.shields.io/badge/Totals_correct-94%25-brightgreen)
![Exact match](https://img.shields.io/badge/Exact_match-57%25-yellow)

I fine-tuned **Llama-3.2-3B-Instruct** with QLoRA on a free Colab T4 GPU to turn receipt text into structured JSON (items, quantities, prices, tax, totals). Then I compared it with **GPT-5.4 mini** on the same 100 test receipts.

## Key findings

| | |
|---|---|
| **Fine-tuning did the work** | Field F1 rose from 37.8% to 92.0%, and fully correct receipts from 0% to 57%. |
| **It beat GPT-5.4 mini** | 92.0% vs. 82.6% field F1, and 57% vs. 34% exact match, even when GPT-5.4 mini was given 3 solved examples. |
| **Cheaper, but slower** | About 2.4× less per 1,000 receipts ($0.35 vs. $0.82). About 3× slower per receipt (3.56 s vs. 1.02 s), run one at a time on a free T4. |
| **Quantities were the big gap** | GPT-5.4 mini (0-shot) missed the quantity field 51 times across the test set; the fine-tuned model missed it 8 times. |

Jump to: [Example](#example) · [How LoRA works](#how-lora-fine-tuning-works-here) · [Results](#results) · [Metrics](#metrics) · [Error analysis](#where-the-models-go-wrong) · [Method](#how-it-works) · [Run it](#run-it)

## Example

A real receipt from the test set, which the model never saw during training.

**Input (receipt text):**
```
901016 -TICKET CP
2 60.000 60.000
TOTAL DISC $ -60.000
TAX 5.455
Subtotal 60.000
TOTAL (Qty 2.00 60.000
EDC CIMB NIAGA No: xx7730 60.000
```

**Fine-tuned model output:**
```json
{
  "menu": [{"nm": "-TICKET CP", "num": "901016", "unitprice": "60.000", "cnt": "2", "price": "60.000"}],
  "sub_total": {"subtotal_price": "60.000", "discount_price": "-60.000", "tax_price": "5.455"},
  "total": {"total_price": "60.000", "creditcardprice": "60.000", "menuqty_cnt": "2.00"}
}
```

**Correct answer:**
```json
{
  "menu": [{"nm": "-TICKET CP", "num": "901016", "cnt": "2", "price": "60.000", "itemsubtotal": "60.000"}],
  "sub_total": {"subtotal_price": "60.000", "discount_price": "-60.000", "tax_price": "5.455"},
  "total": {"total_price": "60.000", "creditcardprice": "60.000", "menuqty_cnt": "2.00"}
}
```

Every field matches except one: the model labelled the second `60.000` as `unitprice` instead of `itemsubtotal`.

## How LoRA fine-tuning works here

```mermaid
flowchart LR
    X["Input x<br/>token vector"] --> W["Original weight W<br/>3072 × 3072<br/>frozen, 4-bit"]
    X --> A["LoRA A<br/>3072 → 16<br/>trainable"]
    A --> B["LoRA B<br/>16 → 3072<br/>trainable"]
    W --> S(("+"))
    B --> S
    S --> Y["Output<br/>W·x + B·A·x"]
    classDef frozen fill:#eeeeee,stroke:#888888,color:#222222
    classDef train fill:#d8f3ea,stroke:#0f6e56,color:#08503f
    class W frozen
    class A,B train
```

The original model weights stay frozen. Next to each weight matrix sits a small adapter of two thin matrices, A and B, and only these are trained. Their output is added to the original's, so the model's behaviour changes without its weights changing. Adapters sit on all 7 attention and MLP projections in each of the model's 28 layers: 196 adapters, 24.3M trainable parameters, 0.75% of the model.

## Results

![Results](results.png)

CORD-v2 test set, 100 receipts. Same prompt for every model.

| Model | Valid JSON % | Field F1 % | Total correct % | Exact match % | Seconds / receipt | $ / 1k receipts |
|---|---|---|---|---|---|---|
| Llama-3.2-3B, before fine-tuning | 93.0 | 37.8 | 58.0 | 0.0 | 5.88 | 0.57 |
| **Llama-3.2-3B, fine-tuned (QLoRA)** | **100.0** | **92.0** | **94.0** | **57.0** | 3.56 | **0.35** |
| GPT-5.4 mini, 0-shot | 100.0 | 75.0 | 88.0 | 21.0 | 1.09 | 0.66 |
| GPT-5.4 mini, 3-shot | 100.0 | 82.6 | 90.0 | 34.0 | **1.02** | 0.82 |

- **Fine-tuning made the difference:** field F1 rose from 37.8% to 92.0%, and fully correct receipts from 0 to 57.
- **The 3B model beats GPT-5.4 mini on every accuracy metric**, even when GPT-5.4 mini sees 3 solved examples in its prompt.
- **GPT-5.4 mini is about 3× faster.** The 3B model ran one receipt at a time on a free T4, with no batching or inference server. I did not test faster serving.

GPT-5.4 mini: reasoning effort `none` (its default), prices $0.75 / $0.075 cached / $4.50 per 1M input / cached / output tokens (Dec 2026). The 3B model's cost is GPU time × an assumed $0.35/hour for a T4.

## Metrics

| Metric | Question it answers |
|---|---|
| Valid JSON % | Could a program read the reply at all? |
| Field F1 % | Of all (field, value) pairs, how many are right? Balances made-up fields (precision) against missed ones (recall). Standard metric for CORD. |
| Total correct % | Is the grand total right? The number a business needs most. |
| Exact match % | Is every single field on the receipt right? |
| Seconds / receipt, $ / 1k receipts | Speed and running cost |

## Where the models go wrong

Most-missed fields across the 100 test receipts:

| Fine-tuned 3B | Misses | GPT-5.4 mini (0-shot) | Misses |
|---|---|---|---|
| `menu.nm` (item name) | 22 | `menu.nm` | 55 |
| `menu.sub.nm` (sub-item name) | 10 | `menu.cnt` (quantity) | 51 |
| `total.cashprice` | 8 | `menu.unitprice` | 27 |
| `menu.num` (item code) | 8 | `menu.sub.nm` | 26 |
| `menu.cnt` | 8 | `menu.price` | 23 |

- **GPT-5.4 mini's biggest gap is quantities (51 misses vs. 8).** CORD labels quantities exactly as printed, often `"1 x"` or `"2.00"`, and a general model probably cleans these up to `"1"`, which counts as wrong here. So a large part of the fine-tuned model's lead likely comes from learning the dataset's exact conventions from 800 examples, which few-shot prompting only partly teaches. That is a real advantage of fine-tuning when output must match a fixed format, but it is not proof that the 3B model "understands receipts better."
- **Both models struggle most with item names and sub-items** (e.g. add-ons listed under a main item). Long names get cut or merged, and sub-items get mixed up with main items.

## How it works

**Data.** [CORD-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2): 1,000 Indonesian shop receipts (800 train / 100 validation / 100 test), CC BY 4.0. Each receipt has its words with positions and a labelled JSON answer. I rebuild the receipt text by grouping words into lines (top to bottom, left to right), and normalise the answer so single items are always lists. Examples are 451 tokens on average, 1,169 at most.

**Format.** Each receipt becomes a chat: *system* (role) → *user* (instructions + receipt text) → *assistant* (JSON answer), formatted with the Llama 3.1 chat template.

**Training.**

| Setting | Value |
|---|---|
| Base model | `unsloth/Llama-3.2-3B-Instruct`, loaded in 4-bit (QLoRA) |
| LoRA | rank 16, alpha 16, on all attention and MLP projections (q, k, v, o, gate, up, down) |
| Trainable parameters | 24.3M of 3.24B (0.75%) |
| Loss | on the JSON answer only (`train_on_responses_only`) |
| Schedule | 2 epochs, learning rate 2e-4, 10 warmup steps |
| Hardware / time | free Colab T4, about 14 minutes |

Unsloth packed the 800 examples into 186 training rows, which gave 186 steps. Validation loss fell from 0.043 to 0.023 and was still flat-to-falling at the end, so there was no sign of overfitting.

![Training and validation loss](loss_curve.png)

**Evaluation.** Greedy decoding (`do_sample=False`), one receipt at a time, on the 100 test receipts the model never trained on. All models get the same system prompt and instructions. 3-shot GPT-5.4 mini also gets the first 3 training receipts as solved examples.

## Run it

Open `receipt_json_finetune.ipynb` in Google Colab, select a **T4 GPU** (Runtime → Change runtime type), and run the cells top to bottom. The GPT-5.4 mini comparison needs an OpenAI API key in Colab's Secrets panel as `OPENAI_API_KEY`.

## Files

```
receipt_json_finetune.ipynb   the full project: data, training, evaluation, comparison
results.png                   results chart
loss_curve.png                training and validation loss
```
