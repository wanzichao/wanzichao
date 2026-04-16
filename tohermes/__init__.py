"""
tohermes - 将主流 LLM 训练数据格式转换为 NousResearch Hermes ChatML 格式
"""

from .converter import convert, convert_file

__version__ = "0.1.0"
__all__ = ["convert", "convert_file"]
