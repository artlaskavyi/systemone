# System One Decision Model

This repository includes the implementation of a Jev-like System One model based on `Qwen/Qwen3.5-2B`.

## Approach: 1-of-N Logit Extraction

All three `/v1/systemone` question types are unified into a single 1-token classification task under a shared prompt template. During fine-tuning (LoRA SFT), loss is computed strictly on the single answer token. At inference time, raw logits for the allowed tokens are scaled by a calibration temperature $T$ (fitted on `val.jsonl` via NLL minimization) and passed through `softmax`:

| Question Type | Allowed Tokens | Post-processing |
| :--- | :--- | :--- |
| **`noul`** | `Y`, `N` | Returns $p(\text{Y}) \in [0, 1]$. |
| **`choice`** | `A`, `B`, `C`, ... ($K$ options) | Returns `argmax` as `choice`, full `probabilities` map, and `confidence`. |
| **`score`** | `0`, `1`, ..., $K-1$ (ordered scale) | Computes expected value $\text{score} = \sum_{i=0}^{K-1} i \cdot p_i$, plus `probabilities`, `confidence`, and `legend`. |

## Datasets

Training, validation, and test splits are built by converting five Hugging Face datasets into the unified prompt format:

- **`noul`:** `google/boolq`, `nyu-mll/multi_nli`
- **`choice`:** `PolyAI/banking77`, `ehovy/race`
- **`score`:** `Yelp/yelp_review_full` (3-level and 5-level scales)

## Repository Structure

```text
systemone-lab/
├── prompts.py          # Shared prompt builder and allowed-token mapping for noul/choice/score
├── data/
│   ├── val.jsonl
│   └── test.jsonl
├── train.ipynb         # Dataset preparation + LoRA SFT
├── inference.py        # Model + LoRA loader, logit extraction, softmax & score calculation
├── calibrate.py        # Temperature Scaling on val.jsonl
├── eval.py             # Accuracy / ECE / Brier evaluation on test.jsonl
└── server.py
```

## How to run

```bash
pip install -r requirements.txt
unzip adapter.zip
python inference.py
uvicorn server:app --port 8000
```
