import json
import os
import random

from datasets import load_dataset

from prompts import build_choice_prompt, build_noul_prompt, build_score_prompt

SEED = 42
MAX_LEN = 1024
YELP_5 = ["Terrible", "Bad", "Okay", "Good", "Great"]
YELP_3 = ["Negative", "Neutral", "Positive"]


def fits(prompt, tokenizer):
    return len(tokenizer.encode(prompt, add_special_tokens=False)) < MAX_LEN


def split_half(ds):
    ds = ds.shuffle(seed=SEED)
    mid = len(ds) // 2
    return ds.select(range(mid)), ds.select(range(mid, len(ds)))


def take_noul(rows, to_item, limit, tokenizer):
    half = limit // 2
    yes, no = [], []
    for row in rows.shuffle(seed=SEED):
        item = to_item(row)
        if item is None or not fits(item["prompt"], tokenizer):
            continue
        if item["label"] == "Y" and len(yes) < half:
            yes.append(item)
        elif item["label"] == "N" and len(no) < half:
            no.append(item)
        if len(yes) == half and len(no) == half:
            break
    return yes + no


def get_boolq(tokenizer):
    ds = load_dataset("google/boolq")
    val_raw, test_raw = split_half(ds["validation"])

    def to_item(row):
        q = row["question"] if row["question"].endswith("?") else row["question"] + "?"
        prompt, allowed = build_noul_prompt(row["passage"], q)
        return {"type": "noul", "prompt": prompt, "allowed_tokens": allowed, "label": "Y" if row["answer"] else "N"}

    return (
        take_noul(ds["train"], to_item, 2000, tokenizer),
        take_noul(val_raw, to_item, 200, tokenizer),
        take_noul(test_raw, to_item, 200, tokenizer),
    )


def get_mnli(tokenizer):
    ds = load_dataset("nyu-mll/multi_nli")

    def to_item(row):
        if row["label"] == 1:
            return None
        q = f'Does the statement "{row["hypothesis"]}" follow from the text?'
        prompt, allowed = build_noul_prompt(row["premise"], q)
        return {"type": "noul", "prompt": prompt, "allowed_tokens": allowed, "label": "Y" if row["label"] == 0 else "N"}

    return (
        take_noul(ds["train"], to_item, 2000, tokenizer),
        take_noul(ds["validation_matched"], to_item, 200, tokenizer),
        take_noul(ds["validation_mismatched"], to_item, 200, tokenizer),
    )


def get_banking(tokenizer):
    ds = load_dataset("PolyAI/banking77")
    names = ds["train"].features["label"].names
    val_raw, test_raw = split_half(ds["test"])

    def take(rows, limit):
        items = []
        for row in rows.shuffle(seed=SEED):
            true_name = names[row["label"]]
            wrong = [n for n in names if n != true_name]
            picked = [true_name] + random.sample(wrong, random.randint(2, 5))
            random.shuffle(picked)
            options = {n.replace("_", " "): "" for n in picked}
            prompt, allowed = build_choice_prompt(row["text"], "Which banking intent matches this customer message?", options)
            if fits(prompt, tokenizer):
                items.append({"type": "choice", "prompt": prompt, "allowed_tokens": allowed, "label": allowed[picked.index(true_name)]})
            if len(items) == limit:
                break
        return items

    return take(ds["train"], 2000), take(val_raw, 200), take(test_raw, 200)


def get_race(tokenizer):
    ds = load_dataset("ehovy/race", "all")

    def take(rows, limit):
        items = []
        for row in rows.shuffle(seed=SEED):
            raw = row["options"]
            true_idx = "ABCD".index(row["answer"])
            order = list(range(len(raw)))
            random.shuffle(order)
            options = {raw[i]: "" for i in order}
            if len(options) != len(order):
                continue
            prompt, allowed = build_choice_prompt(row["article"], row["question"], options)
            if fits(prompt, tokenizer):
                items.append({"type": "choice", "prompt": prompt, "allowed_tokens": allowed, "label": allowed[order.index(true_idx)]})
            if len(items) == limit:
                break
        return items

    return take(ds["train"], 2000), take(ds["validation"], 200), take(ds["test"], 200)


def get_yelp(tokenizer):
    ds = load_dataset("Yelp/yelp_review_full")
    val_raw, test_raw = split_half(ds["test"])

    def take(rows, limit):
        items = []
        for row in rows.shuffle(seed=SEED):
            star = row["label"]
            if len(items) < limit // 2:
                levels, idx = YELP_5, star
            else:
                levels = YELP_3
                idx = 0 if star <= 1 else (1 if star == 2 else 2)
            prompt, allowed = build_score_prompt(row["text"], "Rate the customer's overall satisfaction in this review.", levels)
            if fits(prompt, tokenizer):
                items.append({"type": "score", "prompt": prompt, "allowed_tokens": allowed, "label": allowed[idx]})
            if len(items) == limit:
                break
        return items

    return take(ds["train"], 4000), take(val_raw, 400), take(test_raw, 400)


def save_jsonl(path, items):
    os.makedirs("data", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def prepare_data(tokenizer):
    random.seed(SEED)
    train, val, test = [], [], []
    for loader in [get_boolq, get_mnli, get_banking, get_race, get_yelp]:
        tr, va, te = loader(tokenizer)
        train += tr
        val += va
        test += te
    random.shuffle(train)
    random.shuffle(val)
    random.shuffle(test)
    save_jsonl("data/val.jsonl", val)
    save_jsonl("data/test.jsonl", test)
    return train, val, test