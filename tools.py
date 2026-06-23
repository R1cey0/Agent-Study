"""
tools.py
========

工具定义模块。

本模块包含两部分内容：
1. 真正干活的 Python 函数（query_current_time / list_directory / read_file）
2. 工具的 JSON Schema 描述（TOOLS_SCHEMA），用于告诉 LLM 工具的名字、用途、参数

学习要点：
- OpenAI 的 Function Calling 通过一份"工具说明书"（JSON Schema）告诉模型有哪些工具可用。
- 模型不会真的去执行函数，它只会输出"我想调用某个工具，参数是 XX"。
- 真正调用 Python 函数的工作由我们（Agent 主循环）来完成。
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any


# ---------------------------------------------------------------------------
# 一、工具的具体实现（普通 Python 函数）
# ---------------------------------------------------------------------------

def query_current_time() -> str:
    """查询当前时间（本地时间），返回字符串形式。"""
    # 使用 datetime 拿到当前时间，并格式化成易读字符串
    now = datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S")


def list_directory(path: str = ".") -> str:
    """列出指定目录下的文件与子目录。

    参数:
        path: 目录路径，缺省值为当前目录"."。
    返回:
        一段文本，包含目录中所有条目，每行一个。
    """
    # 安全检查：路径必须存在且是目录
    if not os.path.exists(path):
        return f"错误：路径不存在 -> {path}"
    if not os.path.isdir(path):
        return f"错误：不是一个目录 -> {path}"

    # 拿到目录下所有条目（不递归）
    entries = sorted(os.listdir(path))
    if not entries:
        return f"目录 {path} 是空的。"

    # 给每个条目标注它是文件还是目录，方便 LLM 理解
    lines = []
    for name in entries:
        full = os.path.join(path, name)
        kind = "[DIR] " if os.path.isdir(full) else "[FILE]"
        lines.append(f"{kind} {name}")
    return "\n".join(lines)


def read_file(path: str, max_chars: int = 4000) -> str:
    """读取一个文本文件的内容。

    参数:
        path: 文件路径。
        max_chars: 最多读取的字符数，避免一次性塞太多内容给 LLM。
    返回:
        文件内容（可能被截断）。
    """
    if not os.path.exists(path):
        return f"错误：文件不存在 -> {path}"
    if not os.path.isfile(path):
        return f"错误：不是一个文件 -> {path}"

    try:
        # 以 UTF-8 读取文本；遇到无法解码的字节就用替换符代替，避免抛异常
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read(max_chars + 1)  # 多读 1 个字符，判断是否被截断
    except Exception as e:
        return f"错误：读取文件时发生异常 -> {e}"

    # 如果超出长度，则截断并提示
    if len(content) > max_chars:
        content = content[:max_chars] + f"\n...[内容已截断，仅显示前 {max_chars} 个字符]"
    return content


# ---------------------------------------------------------------------------
# 二、工具的 JSON Schema 描述（提供给 LLM 看的说明书）
# ---------------------------------------------------------------------------
# OpenAI Function Calling 协议要求每个工具长这个样子：
# {
#   "type": "function",
#   "function": {
#       "name": "工具名",
#       "description": "工具用途，写得越清楚 LLM 越知道何时该调用",
#       "parameters": {  # JSON Schema 描述参数
#           "type": "object",
#           "properties": { ... },
#           "required": [ ... ]
#       }
#   }
# }

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "query_current_time",
            "description": "查询当前的本地时间，返回 'YYYY-MM-DD HH:MM:SS' 格式的字符串。当用户询问『现在几点』、『今天是几号』等问题时使用。",
            "parameters": {
                "type": "object",
                "properties": {},   # 无参数
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "列出指定目录下的所有文件和子目录。当用户想知道某个文件夹里有什么东西时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "要查看的目录路径，例如 '.' 表示当前目录，'./src' 表示 src 子目录。",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取一个文本文件的全部内容（如果过长会被截断）。当用户想看某个文件的内容时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "要读取的文件路径。",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "最多读取的字符数，默认 4000。",
                    },
                },
                "required": ["path"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# 三、工具分发表：根据工具名字找到对应的 Python 函数
# ---------------------------------------------------------------------------
# 当 LLM 返回 "我想调用 query_current_time" 时，我们用这张表查到真正的函数对象。
TOOL_REGISTRY = {
    "query_current_time": query_current_time,
    "list_directory": list_directory,
    "read_file": read_file,
}
