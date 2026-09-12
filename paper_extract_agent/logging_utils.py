"""paper_extract_agent 的轻量日志工具。"""

from __future__ import annotations

from datetime import datetime


def print_event(message: str, level: str = "INFO", module: str = "paper_extract_agent") -> None:
    """打印带时间戳的日志行，外层 ConsoleLogger 会负责写入文件。"""
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"{stamp} [{level}] {module}: {message}")
