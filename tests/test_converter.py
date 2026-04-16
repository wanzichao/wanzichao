"""
tohermes 转换器单元测试
"""

import json
import tempfile
from pathlib import Path

import pytest

from tohermes.converter import convert, convert_file, detect_format


# ---------------------------------------------------------------------------
# detect_format 测试
# ---------------------------------------------------------------------------

class TestDetectFormat:
    def test_alpaca(self):
        assert detect_format({"instruction": "hi", "output": "hello"}) == "alpaca"

    def test_alpaca_with_input(self):
        assert detect_format({"instruction": "hi", "input": "context", "output": "hello"}) == "alpaca"

    def test_openai(self):
        sample = {"messages": [{"role": "user", "content": "hi"}]}
        assert detect_format(sample) == "openai"

    def test_sharegpt(self):
        sample = {"conversations": [{"from": "human", "value": "hi"}]}
        assert detect_format(sample) == "sharegpt"

    def test_raw(self):
        assert detect_format({"prompt": "hi", "response": "hello"}) == "raw"

    def test_raw_io(self):
        assert detect_format({"input": "hi", "output": "hello"}) == "raw_io"

    def test_qa(self):
        assert detect_format({"question": "hi", "answer": "hello"}) == "qa"

    def test_unknown_raises(self):
        with pytest.raises(ValueError):
            detect_format({"foo": "bar"})


# ---------------------------------------------------------------------------
# Alpaca 转换测试
# ---------------------------------------------------------------------------

class TestAlpacaConvert:
    def test_basic(self):
        sample = {"instruction": "Tell me a joke", "input": "", "output": "Why did..."}
        result = convert(sample)
        convs = result["conversations"]
        assert len(convs) == 2
        assert convs[0]["from"] == "human"
        assert convs[0]["value"] == "Tell me a joke"
        assert convs[1]["from"] == "gpt"
        assert convs[1]["value"] == "Why did..."

    def test_with_input(self):
        sample = {"instruction": "Translate", "input": "Hello", "output": "你好"}
        result = convert(sample)
        convs = result["conversations"]
        assert "Translate" in convs[0]["value"]
        assert "Hello" in convs[0]["value"]

    def test_with_system(self):
        sample = {"instruction": "hi", "input": "", "output": "hello"}
        result = convert(sample, system="You are helpful.")
        convs = result["conversations"]
        assert convs[0]["from"] == "system"
        assert convs[0]["value"] == "You are helpful."
        assert len(convs) == 3

    def test_sample_system_field(self):
        sample = {"instruction": "hi", "input": "", "output": "hello", "system": "Be concise."}
        result = convert(sample)
        convs = result["conversations"]
        assert convs[0]["from"] == "system"
        assert convs[0]["value"] == "Be concise."


# ---------------------------------------------------------------------------
# ShareGPT 转换测试
# ---------------------------------------------------------------------------

class TestShareGPTConvert:
    def test_basic(self):
        sample = {
            "conversations": [
                {"from": "human", "value": "Hello"},
                {"from": "gpt", "value": "Hi!"},
            ]
        }
        result = convert(sample)
        convs = result["conversations"]
        assert convs[0]["from"] == "human"
        assert convs[1]["from"] == "gpt"

    def test_with_system_turn(self):
        sample = {
            "conversations": [
                {"from": "system", "value": "Be nice."},
                {"from": "human", "value": "Hello"},
                {"from": "gpt", "value": "Hi!"},
            ]
        }
        result = convert(sample)
        convs = result["conversations"]
        assert convs[0]["from"] == "system"
        assert len(convs) == 3

    def test_system_override(self):
        sample = {
            "conversations": [
                {"from": "system", "value": "Old system."},
                {"from": "human", "value": "Hello"},
                {"from": "gpt", "value": "Hi!"},
            ]
        }
        result = convert(sample, system="New system.")
        convs = result["conversations"]
        assert convs[0]["value"] == "New system."

    def test_inject_system(self):
        sample = {
            "conversations": [
                {"from": "human", "value": "Hello"},
                {"from": "gpt", "value": "Hi!"},
            ]
        }
        result = convert(sample, system="Injected.")
        convs = result["conversations"]
        assert convs[0]["from"] == "system"
        assert convs[0]["value"] == "Injected."
        assert len(convs) == 3


# ---------------------------------------------------------------------------
# OpenAI 转换测试
# ---------------------------------------------------------------------------

class TestOpenAIConvert:
    def test_basic(self):
        sample = {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi!"},
            ]
        }
        result = convert(sample)
        convs = result["conversations"]
        assert convs[0]["from"] == "human"
        assert convs[1]["from"] == "gpt"

    def test_with_system(self):
        sample = {
            "messages": [
                {"role": "system", "content": "Be helpful."},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi!"},
            ]
        }
        result = convert(sample)
        convs = result["conversations"]
        assert convs[0]["from"] == "system"
        assert len(convs) == 3

    def test_explicit_format(self):
        sample = {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi!"},
            ]
        }
        result = convert(sample, fmt="openai")
        assert result["conversations"][0]["from"] == "human"


# ---------------------------------------------------------------------------
# Raw / QA 转换测试
# ---------------------------------------------------------------------------

class TestRawConvert:
    def test_prompt_response(self):
        sample = {"prompt": "What is 2+2?", "response": "4"}
        result = convert(sample)
        convs = result["conversations"]
        assert convs[0]["from"] == "human"
        assert convs[0]["value"] == "What is 2+2?"
        assert convs[1]["from"] == "gpt"
        assert convs[1]["value"] == "4"

    def test_input_output(self):
        sample = {"input": "Translate: Hello", "output": "你好"}
        result = convert(sample)
        convs = result["conversations"]
        assert convs[0]["from"] == "human"
        assert convs[1]["from"] == "gpt"

    def test_qa(self):
        sample = {"question": "Capital of France?", "answer": "Paris"}
        result = convert(sample)
        convs = result["conversations"]
        assert convs[0]["from"] == "human"
        assert convs[1]["from"] == "gpt"
        assert convs[1]["value"] == "Paris"


# ---------------------------------------------------------------------------
# convert_file 测试
# ---------------------------------------------------------------------------

class TestConvertFile:
    def test_jsonl_to_jsonl(self, tmp_path):
        data = [
            {"instruction": "Hello", "input": "", "output": "Hi"},
            {"instruction": "Bye", "input": "", "output": "Goodbye"},
        ]
        input_file = tmp_path / "input.jsonl"
        output_file = tmp_path / "output.jsonl"
        input_file.write_text("\n".join(json.dumps(d) for d in data), encoding="utf-8")

        count = convert_file(input_file, output_file)

        assert count == 2
        lines = output_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        result = json.loads(lines[0])
        assert "conversations" in result
        assert result["conversations"][0]["from"] == "human"

    def test_json_array_to_json(self, tmp_path):
        data = [
            {"instruction": "Hello", "input": "", "output": "Hi"},
        ]
        input_file = tmp_path / "input.json"
        output_file = tmp_path / "output.json"
        input_file.write_text(json.dumps(data), encoding="utf-8")

        count = convert_file(input_file, output_file, output_format="json")

        assert count == 1
        result = json.loads(output_file.read_text(encoding="utf-8"))
        assert isinstance(result, list)
        assert result[0]["conversations"][0]["from"] == "human"

    def test_with_global_system(self, tmp_path):
        data = [{"instruction": "Hi", "input": "", "output": "Hello"}]
        input_file = tmp_path / "input.jsonl"
        output_file = tmp_path / "output.jsonl"
        input_file.write_text(json.dumps(data[0]), encoding="utf-8")

        convert_file(input_file, output_file, system="Global system.")

        result = json.loads(output_file.read_text(encoding="utf-8"))
        assert result["conversations"][0]["from"] == "system"
        assert result["conversations"][0]["value"] == "Global system."
