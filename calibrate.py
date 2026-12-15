import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from eval import ece_score, load_jsonl, nll_score
from inference import QUESTION_TYPES, label_probs, load_model


def collect_logits(data_path, adapter, cache_path, recompute=False):
    if os.path.exists(cache_path) and not recompute:
        print(f"Loading cached logits from {cache_path}")
        return torch.load(cache_path)

    rows = load_jsonl(data_path)
    tokenizer, model = load_model(adapter)
    cache = {t: {"logits": [], "labels": []} for t in QUESTION_TYPES}
    for i, row in enumerate(rows):
        logits, _ = label_probs(tokenizer, model, row["prompt"], row["allowed_tokens"], return_logits=True)
        cache[row["type"]]["logits"].append(torch.tensor(logits))
        cache[row["type"]]["labels"].append(row["allowed_tokens"].index(row["label"]))
        if (i + 1) % 50 == 0 or i + 1 == len(rows):
            print(f"  {i + 1}/{len(rows)}", file=sys.stderr)

    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    torch.save(cache, cache_path)
    print(f"Saved logits to {cache_path}")
    return cache


def mean_nll(logits_list, labels, temperature):
    losses = [F.cross_entropy((lg / temperature).unsqueeze(0), torch.tensor([y])) for lg, y in zip(logits_list, labels)]
    return torch.stack(losses).mean()


def fit_temperature(logits_list, labels):
    log_t = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = mean_nll(logits_list, labels, log_t.exp())
        loss.backward()
        return loss

    optimizer.step(closure)
    t = float(log_t.detach().exp())

    with torch.no_grad():
        grid = np.linspace(0.5, 5.0, 46)
        grid_losses = [float(mean_nll(logits_list, labels, g)) for g in grid]
        grid_t = float(grid[int(np.argmin(grid_losses))])
        if not np.isfinite(t) or t <= 0 or float(mean_nll(logits_list, labels, t)) > min(grid_losses):
            print(f"  LBFGS result T={t} is worse than grid search, using grid T={grid_t}")
            t = grid_t
    return t


def probs_at(logits_list, temperature):
    return [torch.softmax(lg / temperature, dim=-1).tolist() for lg in logits_list]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/val.jsonl")
    parser.add_argument("--adapter", default="lora_adapter")
    parser.add_argument("--cache", default="results/val_logits.pt")
    parser.add_argument("--recompute", action="store_true", help="ігнорувати кеш логітів")
    parser.add_argument("--out", default="calibration.json")
    args = parser.parse_args()

    adapter = None if args.adapter.lower() == "none" else args.adapter
    cache = collect_logits(args.data, adapter, args.cache, args.recompute)

    temps = {}
    print(f"\n{'type':8}{'T':>8}{'ECE before':>12}{'ECE after':>12}{'NLL before':>12}{'NLL after':>12}")
    for qtype in QUESTION_TYPES:
        logits_list, labels = cache[qtype]["logits"], cache[qtype]["labels"]
        if not logits_list:
            continue
        t = fit_temperature(logits_list, labels)
        temps[qtype] = t
        before, after = probs_at(logits_list, 1.0), probs_at(logits_list, t)
        print(
            f"{qtype:8}{t:8.3f}"
            f"{ece_score(before, labels):12.4f}{ece_score(after, labels):12.4f}"
            f"{nll_score(before, labels):12.4f}{nll_score(after, labels):12.4f}"
        )

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(temps, f, indent=2)
    print(f"\nSaved {args.out}: {temps}")


if __name__ == "__main__":
    main()
