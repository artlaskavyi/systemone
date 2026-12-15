import argparse
import json
import math
import os
import sys
import time

import numpy as np
from scipy.stats import spearmanr

from inference import QUESTION_TYPES, label_probs, load_calibration, load_model

N_BINS = 15


def accuracy(probs, labels):
    return float(np.mean([int(np.argmax(p)) == y for p, y in zip(probs, labels)]))


def ece_bins(probs, labels, n_bins=N_BINS):
    conf = np.array([max(p) for p in probs])
    correct = np.array([int(np.argmax(p)) == y for p, y in zip(probs, labels)], dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if mask.sum() > 0:
            bins.append((float(conf[mask].mean()), float(correct[mask].mean()), int(mask.sum())))
    return bins


def ece_score(probs, labels, n_bins=N_BINS):
    n = len(probs)
    return float(sum(count / n * abs(c - a) for c, a, count in ece_bins(probs, labels, n_bins)))


def brier_score(probs, labels):
    total = 0.0
    for p, y in zip(probs, labels):
        total += sum((pk - (1.0 if k == y else 0.0)) ** 2 for k, pk in enumerate(p))
    return total / len(probs)


def nll_score(probs, labels):
    return float(np.mean([-math.log(max(p[y], 1e-12)) for p, y in zip(probs, labels)]))


def compute_metrics(probs, labels, qtype=None):
    metrics = {
        "n": len(probs),
        "accuracy": accuracy(probs, labels),
        "ece": ece_score(probs, labels),
        "brier": brier_score(probs, labels),
        "nll": nll_score(probs, labels),
    }
    if qtype == "score":
        expected = [sum(i * pi for i, pi in enumerate(p)) for p in probs]
        predicted = [int(np.argmax(p)) for p in probs]
        metrics["mae_argmax"] = float(np.mean([abs(pr - y) for pr, y in zip(predicted, labels)]))
        metrics["mae_expected"] = float(np.mean([abs(e - y) for e, y in zip(expected, labels)]))
        metrics["spearman"] = float(spearmanr(expected, labels).statistic)
    return metrics

def save_reliability_diagram(probs, labels, title, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bins = ece_bins(probs, labels)
    conf = [b[0] for b in bins]
    acc = [b[1] for b in bins]
    sizes = [b[2] for b in bins]

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    ax.plot(conf, acc, marker="o", color="tab:blue", label="Model")
    for c, a, s in zip(conf, acc, sizes):
        ax.annotate(str(s), (c, a), textcoords="offset points", xytext=(4, -10), fontsize=7, color="gray")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean confidence in bin")
    ax.set_ylabel("Accuracy in bin")
    ax.set_title(f"{title}\nECE = {ece_score(probs, labels):.3f}")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def load_jsonl(path, limit=None):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if limit:
        per_type = max(1, limit // len(QUESTION_TYPES))
        rows = [r for t in QUESTION_TYPES for r in [x for x in rows if x["type"] == t][:per_type]]
    return rows


def print_table(results):
    cols = ["n", "accuracy", "ece", "brier", "nll", "mae_expected", "spearman", "latency_ms", "input_tokens"]
    print("\n" + "type".ljust(8) + "".join(c.rjust(14) for c in cols))
    for name, m in results.items():
        cells = []
        for c in cols:
            v = m.get(c)
            cells.append("-" if v is None else (str(v) if isinstance(v, int) else f"{v:.4f}"))
        print(name.ljust(8) + "".join(x.rjust(14) for x in cells))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/test.jsonl")
    parser.add_argument("--adapter", default="lora_adapter", help="шлях до LoRA або 'none' для бейзлайну")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-calibration", action="store_true")
    parser.add_argument("--calibration", default="calibration.json")
    parser.add_argument("--out", default="results/eval.json")
    args = parser.parse_args()

    adapter = None if args.adapter.lower() == "none" else args.adapter
    temps = {t: 1.0 for t in QUESTION_TYPES} if args.no_calibration else load_calibration(args.calibration)
    name = os.path.splitext(os.path.basename(args.out))[0]
    out_dir = os.path.dirname(args.out) or "."
    os.makedirs(out_dir, exist_ok=True)

    rows = load_jsonl(args.data, args.limit)
    print(f"Examples: {len(rows)}, adapter: {adapter}, temperatures: {temps}")
    tokenizer, model = load_model(adapter)

    by_type = {t: {"probs": [], "labels": [], "latency": [], "tokens": []} for t in QUESTION_TYPES}
    for i, row in enumerate(rows):
        t0 = time.perf_counter()
        probs, n_tokens = label_probs(tokenizer, model, row["prompt"], row["allowed_tokens"], row["type"], temps[row["type"]])
        latency = (time.perf_counter() - t0) * 1000
        d = by_type[row["type"]]
        d["probs"].append(probs)
        d["labels"].append(row["allowed_tokens"].index(row["label"]))
        d["latency"].append(latency)
        d["tokens"].append(n_tokens)
        if (i + 1) % 50 == 0 or i + 1 == len(rows):
            print(f"  {i + 1}/{len(rows)}", file=sys.stderr)

    results = {}
    all_probs, all_labels, all_latency, all_tokens = [], [], [], []
    for qtype, d in by_type.items():
        if not d["probs"]:
            continue
        m = compute_metrics(d["probs"], d["labels"], qtype)
        m["latency_ms"] = float(np.mean(d["latency"]))
        m["input_tokens"] = float(np.mean(d["tokens"]))
        m["output_tokens"] = 0
        results[qtype] = m
        save_reliability_diagram(
            d["probs"], d["labels"], f"{qtype} ({name})", os.path.join(out_dir, f"reliability_{qtype}_{name}.png")
        )
        all_probs += d["probs"]
        all_labels += d["labels"]
        all_latency += d["latency"]
        all_tokens += d["tokens"]

    overall = compute_metrics(all_probs, all_labels)
    overall["latency_ms"] = float(np.mean(all_latency))
    overall["input_tokens"] = float(np.mean(all_tokens))
    overall["output_tokens"] = 0
    results["overall"] = overall

    print_table(results)
    report = {
        "name": name,
        "data": args.data,
        "adapter": adapter,
        "temperatures": temps,
        "metrics": results,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {args.out} and reliability diagrams to {out_dir}/")


if __name__ == "__main__":
    main()
