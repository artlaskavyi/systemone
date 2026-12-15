import json
import os
import sys
import time

import torch

from prompts import build_prompt

BASE_MODEL = "Qwen/Qwen3.5-2B"
MODEL_ID = "systemone-qwen3.5-2b"
CALIBRATION_PATH = "calibration.json"
QUESTION_TYPES = ["noul", "choice", "score"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_calibration(path=CALIBRATION_PATH):
    temps = {t: 1.0 for t in QUESTION_TYPES}
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            temps.update({k: float(v) for k, v in json.load(f).items()})
    return temps


def pick_dtype():
    if DEVICE == "cuda" and torch.cuda.get_device_capability()[0] < 8:
        return torch.float16
    return torch.bfloat16


def load_model(adapter_path="lora_adapter"):
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    dtype = pick_dtype()
    print(f"Loading {BASE_MODEL} on {DEVICE} in {dtype}")
    model = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, dtype=dtype)
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path, torch_device="cpu")
        model = model.merge_and_unload()
    model.to(DEVICE)
    model.eval()
    return tokenizer, model


_token_id_cache = {}


def token_ids(tokenizer, tokens):
    ids = []
    for tok in tokens:
        if tok not in _token_id_cache:
            encoded = tokenizer.encode(tok, add_special_tokens=False)
            assert len(encoded) == 1, f"Token {tok!r} encodes to {encoded}, expected exactly 1 id"
            _token_id_cache[tok] = encoded[0]
        ids.append(_token_id_cache[tok])
    return ids


@torch.inference_mode()
def label_probs(tokenizer, model, prompt, allowed_tokens, qtype=None, temperature=None, return_logits=False):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    n_tokens = inputs["input_ids"].shape[1]
    last_logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
    logits = last_logits[token_ids(tokenizer, allowed_tokens)].float().cpu()
    if return_logits:
        return logits.tolist(), n_tokens
    if temperature is None:
        temperature = load_calibration()[qtype] if qtype else 1.0
    probs = torch.softmax(logits / temperature, dim=-1)
    return probs.tolist(), n_tokens


def make_answer(question, probs):
    qtype = question["type"]
    if qtype == "noul":
        return {"type": "noul", "noul": probs[0]}

    if qtype == "choice":
        keys = list(question["criteria"].keys())
        pairs = sorted(zip(keys, probs), key=lambda kv: kv[1], reverse=True)
        return {
            "type": "choice",
            "choice": pairs[0][0],
            "probabilities": dict(pairs),
            "confidence": pairs[0][1],
        }

    if qtype == "score":
        levels = list(question["criteria"])
        return {
            "type": "score",
            "score": sum(i * p for i, p in enumerate(probs)),
            "confidence": max(probs),
            "probabilities": {str(i): p for i, p in enumerate(probs)},
            "legend": {str(i): level for i, level in enumerate(levels)},
        }

    raise ValueError(f"Unknown question type: {qtype}")


def systemone(tokenizer, model, request, temperatures=None):
    if temperatures is None:
        temperatures = load_calibration()
    answers = {}
    input_tokens = 0
    for name, question in request["questions"].items():
        qtype = question["type"]
        prompt, allowed = build_prompt(qtype, request["state"], question["instructions"], question.get("criteria"))
        probs, n_tokens = label_probs(tokenizer, model, prompt, allowed, qtype, temperatures[qtype])
        answers[name] = make_answer(question, probs)
        input_tokens += n_tokens
    return {
        "model": MODEL_ID,
        "answers": answers,
        "usage": {"input_tokens": input_tokens, "output_tokens": 0},
    }


EXAMPLE_REQUEST = {
    "model": "jev-latest",
    "state": "Вітаю! З мене двічі списали оплату за місячну підписку. Поверніть, будь ласка, зайве. "
    "Акаунт працює нормально, але я вже третій день не можу до вас додзвонитися.",
    "questions": {
        "department": {
            "type": "choice",
            "instructions": "Яка команда має обробити цей запит?",
            "criteria": {
                "billing": "Рахунки, оплати, повернення коштів",
                "technical": "Баги, збої, помилки системи",
                "sales": "Ціни, нові контракти",
                "other": "Усе інше",
            },
        },
        "frustration": {
            "type": "score",
            "instructions": "Наскільки клієнт роздратований?",
            "criteria": [
                "Спокійний, нейтральний тон",
                "Помірне невдоволення",
                "Сильне роздратування або погрози піти",
            ],
        },
        "wants_refund": {
            "type": "noul",
            "instructions": "Клієнт явно просить повернути кошти?",
        },
    },
}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.perf_counter()
    tokenizer, model = load_model()
    print(f"Model loaded on {DEVICE} in {time.perf_counter() - t0:.1f}s")

    t0 = time.perf_counter()
    response = systemone(tokenizer, model, EXAMPLE_REQUEST)
    elapsed = time.perf_counter() - t0
    print(json.dumps(response, ensure_ascii=False, indent=2))
    print(f"Inference time: {elapsed * 1000:.0f} ms")
