"""
核心转换逻辑：将各种数据格式转换为 Hermes ChatML 格式

Hermes ChatML 格式：
{
    "conversations": [
        {"from": "system", "value": "..."},   # 可选
        {"from": "human",  "value": "..."},
        {"from": "gpt",    "value": "..."},
        ...
    ]
}

支持的输入格式：
- alpaca:   {"instruction": "...", "input": "...", "output": "..."}
- sharegpt: {"conversations": [{"from": "human", "value": "..."}, ...]}
- openai:   {"messages": [{"role": "user", "content": "..."}, ...]}
- raw:      {"prompt": "...", "response": "..."} 或 {"input": "...", "output": "..."}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator


# ---------------------------------------------------------------------------
# Hermes 格式输出结构
# ---------------------------------------------------------------------------

ROLE_TO_HERMES = {
    # OpenAI 风格
    "system": "system",
    "user": "human",
    "assistant": "gpt",
    # ShareGPT 风格
    "human": "human",
    "gpt": "gpt",
    "bot": "gpt",
    # 其他常见别名
    "model": "gpt",
    "AI": "gpt",
    "Human": "human",
    "System": "system",
}


def _make_turn(role: str, value: str) -> dict[str, str]:
    hermes_role = ROLE_TO_HERMES.get(role, role)
    return {"from": hermes_role, "value": value.strip()}


def _to_hermes_sample(conversations: list[dict[str, str]]) -> dict[str, list]:
    return {"conversations": conversations}


# ---------------------------------------------------------------------------
# 格式检测
# ---------------------------------------------------------------------------

def detect_format(sample: dict[str, Any]) -> str:
    """自动推断单条样本的输入格式。"""
    keys = set(sample.keys())

    if "instruction" in keys and "output" in keys:
        return "alpaca"

    if "messages" in keys and isinstance(sample["messages"], list):
        return "openai"

    if "conversations" in keys and isinstance(sample["conversations"], list):
        turns = sample["conversations"]
        if turns and isinstance(turns[0], dict):
            first_keys = set(turns[0].keys())
            if "role" in first_keys:
                return "openai_conversations"
            if "from" in first_keys:
                return "sharegpt"

    if "prompt" in keys and "response" in keys:
        return "raw"

    if "input" in keys and "output" in keys:
        return "raw_io"

    if "question" in keys and "answer" in keys:
        return "qa"

    raise ValueError(
        f"无法自动识别格式，样本 keys：{sorted(keys)}\n"
        "请通过 --format 参数手动指定格式（alpaca / sharegpt / openai / raw）。"
    )


# ---------------------------------------------------------------------------
# 各格式转换器
# ---------------------------------------------------------------------------

def _from_alpaca(sample: dict[str, Any], system: str | None = None) -> dict:
    instruction = sample.get("instruction", "").strip()
    inp = sample.get("input", "").strip()
    output = sample.get("output", "").strip()

    if inp:
        human_text = f"{instruction}\n\n{inp}"
    else:
        human_text = instruction

    turns: list[dict[str, str]] = []
    if system:
        turns.append(_make_turn("system", system))
    elif sample.get("system"):
        turns.append(_make_turn("system", sample["system"]))

    turns.append(_make_turn("human", human_text))
    turns.append(_make_turn("gpt", output))
    return _to_hermes_sample(turns)


def _from_sharegpt(sample: dict[str, Any], system: str | None = None) -> dict:
    raw_turns: list[dict] = sample.get("conversations", [])
    turns: list[dict[str, str]] = []

    # 若外部指定了 system，覆盖原有 system turn
    injected_system = system or sample.get("system", "")
    has_system = False

    for turn in raw_turns:
        role = turn.get("from") or turn.get("role", "")
        value = turn.get("value") or turn.get("content", "")
        hermes_role = ROLE_TO_HERMES.get(role, role)
        if hermes_role == "system":
            has_system = True
            if injected_system:
                value = injected_system  # 覆盖
        turns.append({"from": hermes_role, "value": value.strip()})

    if injected_system and not has_system:
        turns.insert(0, _make_turn("system", injected_system))

    return _to_hermes_sample(turns)


def _from_openai(sample: dict[str, Any], system: str | None = None) -> dict:
    messages: list[dict] = sample.get("messages") or sample.get("conversations", [])
    turns: list[dict[str, str]] = []

    injected_system = system or ""
    has_system = False

    for msg in messages:
        role = msg.get("role") or msg.get("from", "")
        content = msg.get("content") or msg.get("value", "")
        hermes_role = ROLE_TO_HERMES.get(role, role)
        if hermes_role == "system":
            has_system = True
            if injected_system:
                content = injected_system
        turns.append({"from": hermes_role, "value": content.strip()})

    if injected_system and not has_system:
        turns.insert(0, _make_turn("system", injected_system))

    return _to_hermes_sample(turns)


def _from_raw(sample: dict[str, Any], system: str | None = None) -> dict:
    prompt = sample.get("prompt") or sample.get("input", "")
    response = sample.get("response") or sample.get("output", "")
    turns: list[dict[str, str]] = []
    if system or sample.get("system"):
        turns.append(_make_turn("system", system or sample["system"]))
    turns.append(_make_turn("human", prompt.strip()))
    turns.append(_make_turn("gpt", response.strip()))
    return _to_hermes_sample(turns)


def _from_qa(sample: dict[str, Any], system: str | None = None) -> dict:
    question = sample.get("question", "")
    answer = sample.get("answer", "")
    turns: list[dict[str, str]] = []
    if system or sample.get("system"):
        turns.append(_make_turn("system", system or sample["system"]))
    turns.append(_make_turn("human", question.strip()))
    turns.append(_make_turn("gpt", answer.strip()))
    return _to_hermes_sample(turns)


_FORMAT_HANDLERS = {
    "alpaca": _from_alpaca,
    "sharegpt": _from_sharegpt,
    "openai": _from_openai,
    "openai_conversations": _from_openai,
    "raw": _from_raw,
    "raw_io": _from_raw,
    "qa": _from_qa,
}


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------

def convert(
    sample: dict[str, Any],
    fmt: str | None = None,
    system: str | None = None,
) -> dict[str, list]:
    """
    将单条样本转换为 Hermes ChatML 格式。

    Args:
        sample: 输入样本（dict）。
        fmt:    输入格式（alpaca / sharegpt / openai / raw / qa）；
                传 None 时自动检测。
        system: 可选的全局 system prompt；若原样本已有 system，将被此值覆盖。

    Returns:
        Hermes ChatML 格式的 dict。
    """
    resolved_fmt = fmt or detect_format(sample)
    handler = _FORMAT_HANDLERS.get(resolved_fmt)
    if handler is None:
        raise ValueError(
            f"不支持的格式：{resolved_fmt!r}。"
            f"可选值：{sorted(_FORMAT_HANDLERS.keys())}"
        )
    return handler(sample, system=system)


def _iter_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _iter_json(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        yield from data
    else:
        yield data


def convert_file(
    input_path: str | Path,
    output_path: str | Path,
    fmt: str | None = None,
    system: str | None = None,
    output_format: str = "jsonl",
) -> int:
    """
    批量转换文件（JSONL 或 JSON 数组）。

    Args:
        input_path:    输入文件路径（.json 或 .jsonl）。
        output_path:   输出文件路径。
        fmt:           输入格式；None 时逐条自动检测。
        system:        可选全局 system prompt。
        output_format: 输出格式，"jsonl"（默认）或 "json"。

    Returns:
        成功转换的样本数量。
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    if input_path.suffix == ".jsonl":
        samples = _iter_jsonl(input_path)
    else:
        samples = _iter_json(input_path)

    converted = []
    for sample in samples:
        converted.append(convert(sample, fmt=fmt, system=system))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        if output_format == "json":
            json.dump(converted, f, ensure_ascii=False, indent=2)
        else:
            for item in converted:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    return len(converted)
