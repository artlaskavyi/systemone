import string


def build_noul_prompt(state, instructions):
    text = f"State:\n{state}\n\nQuestion:\n{instructions}\n\nOptions:\nY: Yes\nN: No\n\nAnswer:\n"
    return text, ["Y", "N"]


def build_choice_prompt(state, instructions, options):
    allowed = []
    lines = []
    for idx, (key, desc) in enumerate(options.items()):
        token = string.ascii_uppercase[idx]
        allowed.append(token)
        line = f"{token}: {key} - {desc}" if desc else f"{token}: {key}"
        lines.append(line)
    options_block = "\n".join(lines)
    text = f"State:\n{state}\n\nQuestion:\n{instructions}\n\nOptions:\n{options_block}\n\nAnswer:\n"
    return text, allowed


def build_score_prompt(state, instructions, levels):
    allowed = []
    lines = []
    for idx, level in enumerate(levels):
        token = str(idx)
        allowed.append(token)
        lines.append(f"{token}: {level}")
    scale_block = "\n".join(lines)
    text = f"State:\n{state}\n\nQuestion:\n{instructions}\n\nScale:\n{scale_block}\n\nAnswer:\n"
    return text, allowed


def build_prompt(question_type, state, instructions, criteria=None):
    if question_type == "noul":
        return build_noul_prompt(state, instructions)
    if question_type == "choice":
        return build_choice_prompt(state, instructions, criteria)
    if question_type == "score":
        return build_score_prompt(state, instructions, criteria)
    raise ValueError(f"Unknown question type: {question_type}")
