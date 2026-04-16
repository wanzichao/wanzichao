from setuptools import setup, find_packages

setup(
    name="tohermes",
    version="0.1.0",
    description="将主流 LLM 训练数据格式转换为 NousResearch Hermes ChatML 格式",
    author="wanzichao",
    python_requires=">=3.8",
    packages=find_packages(exclude=["tests*"]),
    entry_points={
        "console_scripts": [
            "tohermes=tohermes.cli:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
