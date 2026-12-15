import argparse
import json
import time

import gradio as gr
from pydantic import ValidationError

from inference import EXAMPLE_REQUEST, load_model, systemone
from server import SystemOneRequest

TYPES = ["noul", "choice", "score"]
QUESTION_NAME = "question"
NOUL_OPTIONS = "Y: Так\nN: Ні"
CRITERIA_LABELS = {
    "noul": "Варіанти (для noul завжди Так / Ні)",
    "choice": "Варіанти: один на рядок у форматі «ключ: опис», від 2 до 26",
    "score": "Рівні шкали: один на рядок, від нижчого до вищого, від 2 до 10",
}
EXAMPLES = {q["type"]: q for q in EXAMPLE_REQUEST["questions"].values()}

model_state = {}


def run_model(request):
    return systemone(model_state["tokenizer"], model_state["model"], request)


def parse_criteria(qtype, text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if qtype == "noul" or not lines:
        return None
    if qtype == "score":
        return lines
    criteria = {}
    for line in lines:
        key, _, description = line.partition(":")
        criteria[key.strip()] = description.strip()
    return criteria


def criteria_to_text(criteria):
    if isinstance(criteria, dict):
        return "\n".join(f"{key}: {description}" for key, description in criteria.items())
    if isinstance(criteria, list):
        return "\n".join(criteria)
    return ""


def bar(p, width=20):
    filled = round(p * width)
    return "█" * filled + "░" * (width - filled)


def summarize(response, elapsed):
    lines = []
    for name, a in response["answers"].items():
        lines.append(f"### {name} · `{a['type']}`")
        if a["type"] == "noul":
            lines.append(f"`{bar(a['noul'])}` **Так: {a['noul']:.1%}**")
        elif a["type"] == "choice":
            lines.append(f"Відповідь: **{a['choice']}** (confidence {a['confidence']:.1%})\n")
            lines += [f"- `{bar(p)}` {p:6.1%}  {key}" for key, p in a["probabilities"].items()]
        else:
            lines.append(f"Score: **{a['score']:.2f}** (confidence {a['confidence']:.1%})\n")
            lines += [f"- `{bar(p)}` {p:6.1%}  {level} — {a['legend'][level]}" for level, p in a["probabilities"].items()]
        lines.append("")
    usage = response["usage"]
    lines.append(f"*Вхідних токенів: {usage['input_tokens']}, вихідних: {usage['output_tokens']}, час: {elapsed:.2f} с*")
    return "\n".join(lines)


def format_errors(error):
    return "\n".join(f"{'.'.join(str(part) for part in e['loc'])}: {e['msg']}" for e in error.errors())


def answer(request):
    try:
        request = SystemOneRequest.model_validate(request).model_dump()
    except ValidationError as e:
        raise gr.Error(format_errors(e))
    t0 = time.perf_counter()
    response = run_model(request)
    return summarize(response, time.perf_counter() - t0), response


def answer_from_form(state, qtype, instructions, criteria):
    question = {"type": qtype, "instructions": instructions.strip(), "criteria": parse_criteria(qtype, criteria)}
    return answer({"state": state, "questions": {QUESTION_NAME: question}})


def criteria_box(qtype):
    if qtype == "noul":
        return gr.Textbox(value=NOUL_OPTIONS, label=CRITERIA_LABELS[qtype], lines=4, interactive=False)
    return gr.Textbox(value=criteria_to_text(EXAMPLES[qtype]["criteria"]), label=CRITERIA_LABELS[qtype], lines=4, interactive=True)


def on_type_change(qtype, instructions):
    example_questions = [q["instructions"] for q in EXAMPLES.values()]
    if not instructions.strip() or instructions in example_questions:
        instructions = EXAMPLES[qtype]["instructions"]
    return instructions, criteria_box(qtype)


def answer_from_json(text):
    try:
        request = json.loads(text)
    except json.JSONDecodeError as e:
        raise gr.Error(f"Невалідний JSON: {e}")
    return answer(request)


def build_ui():
    with gr.Blocks(title="System One") as demo:

        with gr.Tab("Форма"):
            state = gr.Textbox(label="State", lines=4, value=EXAMPLE_REQUEST["state"])
            qtype = gr.Radio(TYPES, value="choice", label="Тип запитання")
            instructions = gr.Textbox(label="Запитання", value=EXAMPLES["choice"]["instructions"])
            criteria = criteria_box("choice")
            form_button = gr.Button("Відповісти", variant="primary")

        with gr.Tab("JSON"):
            json_input = gr.Code(
                label="Тіло запиту /v1/systemone",
                language="json",
                value=json.dumps(EXAMPLE_REQUEST, ensure_ascii=False, indent=2),
            )
            json_button = gr.Button("Відповісти", variant="primary")

        summary = gr.Markdown()
        raw = gr.JSON(label="Відповідь API")

        qtype.change(on_type_change, [qtype, instructions], [instructions, criteria])
        form_button.click(answer_from_form, [state, qtype, instructions, criteria], [summary, raw])
        json_button.click(answer_from_json, json_input, [summary, raw])
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default="lora_adapter")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    adapter = None if args.adapter.lower() == "none" else args.adapter
    model_state["tokenizer"], model_state["model"] = load_model(adapter)
    build_ui().launch(server_port=args.port, share=args.share)
