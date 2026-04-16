"""
tohermes 命令行入口

用法示例：
    # 自动检测格式，输出 JSONL
    tohermes input.jsonl output.jsonl

    # 指定输入格式
    tohermes input.json output.jsonl --format alpaca

    # 注入全局 system prompt
    tohermes input.jsonl output.jsonl --system "You are a helpful assistant."

    # 单条样本转换（stdin → stdout）
    echo '{"instruction":"...", "input":"", "output":"..."}' | tohermes -

    # 输出 JSON 数组
    tohermes input.jsonl output.json --output-format json
"""

from __future__ import annotations

import argparse
import json
import sys

from .converter import convert, convert_file


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tohermes",
        description="将 LLM 训练数据转换为 NousResearch Hermes ChatML 格式",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
支持的输入格式：
  alpaca    {"instruction": "...", "input": "...", "output": "..."}
  sharegpt  {"conversations": [{"from": "human", "value": "..."}, ...]}
  openai    {"messages": [{"role": "user", "content": "..."}, ...]}
  raw       {"prompt": "...", "response": "..."} 或 {"input": "...", "output": "..."}
  qa        {"question": "...", "answer": "..."}
  auto      （默认）自动识别以上格式

输出格式（Hermes ChatML）：
  {"conversations": [{"from": "system", "value": "..."}, {"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]}
""",
    )

    parser.add_argument(
        "input",
        help='输入文件路径（.json 或 .jsonl），传 "-" 从 stdin 读取单条 JSON',
    )
    parser.add_argument(
        "output",
        nargs="?",
        default="-",
        help='输出文件路径（默认为 stdout）',
    )
    parser.add_argument(
        "-f", "--format",
        dest="fmt",
        choices=["alpaca", "sharegpt", "openai", "raw", "qa", "auto"],
        default="auto",
        help="输入数据格式（默认：auto 自动检测）",
    )
    parser.add_argument(
        "--system",
        default=None,
        help="全局 system prompt；若原样本已有 system turn，将被此值覆盖",
    )
    parser.add_argument(
        "--output-format",
        choices=["jsonl", "json"],
        default="jsonl",
        help="输出文件格式，jsonl（每行一条，默认）或 json（数组）",
    )
    parser.add_argument(
        "-v", "--version",
        action="version",
        version="%(prog)s 0.1.0",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    fmt = None if args.fmt == "auto" else args.fmt

    # ---- stdin 模式：单条 JSON 转换 ----
    if args.input == "-":
        raw = sys.stdin.read().strip()
        if not raw:
            parser.error("stdin 为空，请提供有效的 JSON 数据。")
        sample = json.loads(raw)
        result = convert(sample, fmt=fmt, system=args.system)
        out = json.dumps(result, ensure_ascii=False)
        if args.output == "-":
            print(out)
        else:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(out + "\n")
        return 0

    # ---- 文件模式：批量转换 ----
    if args.output == "-":
        # 输出到 stdout
        import io
        from pathlib import Path
        from .converter import _iter_json, _iter_jsonl

        input_path = Path(args.input)
        if input_path.suffix == ".jsonl":
            samples = _iter_jsonl(input_path)
        else:
            samples = _iter_json(input_path)

        results = []
        for sample in samples:
            results.append(convert(sample, fmt=fmt, system=args.system))

        if args.output_format == "json":
            print(json.dumps(results, ensure_ascii=False, indent=2))
        else:
            for item in results:
                print(json.dumps(item, ensure_ascii=False))
        return 0

    count = convert_file(
        input_path=args.input,
        output_path=args.output,
        fmt=fmt,
        system=args.system,
        output_format=args.output_format,
    )
    print(f"完成：共转换 {count} 条样本 → {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
