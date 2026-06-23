"""
simple_agent.py
===============

一个最简单的 Agent 实现，不依赖任何 Agent 框架。

整体流程（也就是大家常说的 "ReAct / Tool-Use Loop"）:

    用户输入 ─┐
              ↓
            LLM 思考 ──── 不需要工具 ──→ 直接回答 ──→ 输出给用户
              │
              ↓ 需要工具
            调用工具（Python 本地执行）
              │
              ↓
            把工具结果再发回给 LLM
              │
              ↓
            LLM 继续思考（可能再次调用工具，也可能给出最终回答）
              │
              ↓
            ...直到 LLM 不再要求调用工具，输出最终答案。

学习要点：
- OpenAI Python SDK 用法（chat.completions.create）
- 消息列表 messages 是一段历史对话，role 有 system / user / assistant / tool
- Function Calling：模型在 assistant 消息里返回 tool_calls
- 我们手动执行工具，再把结果以 role="tool" 的消息塞回 messages
- 循环直到模型不再返回 tool_calls
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

# OpenAI 官方 Python SDK：pip install openai
from openai import OpenAI

# 引入我们在 tools.py 里定义好的工具
from tools import TOOLS_SCHEMA, TOOL_REGISTRY


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
# 使用环境变量 OPENAI_API_KEY 来获取 key；也可以改 base_url 接到兼容服务（如 DeepSeek、智谱、本地 vLLM）。
# 这里允许用户通过环境变量 OPENAI_BASE_URL 覆盖默认地址。
API_KEY = os.environ.get("OPENAI_API_KEY")
BASE_URL = os.environ.get("OPENAI_BASE_URL")  # 可选，None 时走官方地址
MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")  # 默认用便宜的小模型即可

# 系统提示词：告诉模型它的身份、能调用什么工具、回答的风格
SYSTEM_PROMPT = (
    "你是一个会使用工具的中文助手。\n"
    "当用户的问题需要查询当前时间、查看目录、读取文件时，请主动调用相应的工具。\n"
    "调用完工具后，用自然语言把结果整理给用户，不要直接抛出原始 JSON。\n"
    "如果用户的问题与工具无关，直接回答即可，不需要调用工具。"
)

# 一次对话里最多允许的工具调用轮数，防止模型陷入死循环
MAX_TOOL_ROUNDS = 5


# ---------------------------------------------------------------------------
# Agent 主循环
# ---------------------------------------------------------------------------

def run_agent(user_input: str, client: OpenAI, verbose: bool = True) -> str:
    """根据一条用户输入，运行一次完整的 Agent 流程，返回最终回答字符串。

    参数:
        user_input: 用户提问。
        client: OpenAI 客户端对象。
        verbose: 是否打印每一步的中间过程（学习时建议开启）。
    """

    # messages 是与 LLM 的对话历史；Function Calling 流程中需要不断往里追加内容。
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_input},
    ]

    # 工具调用循环
    for round_idx in range(MAX_TOOL_ROUNDS):
        if verbose:
            print(f"\n--- 第 {round_idx + 1} 轮：请求 LLM ---")

        # 1) 调用 LLM，告诉它有哪些工具可用
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS_SCHEMA,        # 工具说明书
            tool_choice="auto",        # 由模型自行决定要不要调工具
            temperature=0.3,
        )

        # OpenAI 返回的 message 对象（一个 assistant 消息）
        msg = response.choices[0].message

        # 2) 判断模型有没有要求调用工具
        tool_calls = msg.tool_calls or []

        if not tool_calls:
            # 没有工具调用 → 这就是最终答案
            final_answer = msg.content or ""
            if verbose:
                print("LLM 给出了最终回答（无工具调用）。")
            return final_answer

        # 3) 把 assistant 这条带 tool_calls 的消息原样追加进对话历史
        #    role="assistant" + tool_calls 字段，是 OpenAI 协议要求的格式
        messages.append(
            {
                "role": "assistant",
                "content": msg.content,  # 模型可能同时给一段思考文本，也可能为 None
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ],
            }
        )

        # 4) 依次执行每一个 tool_call，并把结果作为 role="tool" 消息塞回历史
        for tc in tool_calls:
            tool_name = tc.function.name
            # 参数是一段 JSON 字符串，需要解析成 dict
            try:
                tool_args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                tool_args = {}

            if verbose:
                print(f"  → LLM 请求调用工具: {tool_name}({tool_args})")

            # 在工具注册表里查到真正的 Python 函数
            func = TOOL_REGISTRY.get(tool_name)
            if func is None:
                # 兜底：模型可能幻觉出不存在的工具名
                tool_result = f"错误：未注册的工具 {tool_name}"
            else:
                try:
                    tool_result = func(**tool_args)
                except TypeError as e:
                    # 参数对不上时给个友好提示，让模型自己重试
                    tool_result = f"错误：工具参数不正确 -> {e}"
                except Exception as e:
                    tool_result = f"错误：工具执行异常 -> {e}"

            if verbose:
                preview = str(tool_result)
                if len(preview) > 200:
                    preview = preview[:200] + "..."
                print(f"  ← 工具返回: {preview}")

            # 把工具结果以协议要求的格式追加回 messages
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,            # 必填，告诉模型这是哪一次调用的结果
                    "name": tool_name,
                    "content": str(tool_result),       # 必须是字符串
                }
            )

        # 进入下一轮循环：把工具结果再喂给 LLM，让它继续思考

    # 如果循环超过 MAX_TOOL_ROUNDS 还没结束，说明模型可能在反复调用工具，强制收尾
    return "（已达到最大工具调用轮数，仍未得到最终回答，请尝试换个问法。）"


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------

def main() -> None:
    """简单的 REPL 循环：读取用户输入 → 调用 Agent → 打印回答。"""

    if not API_KEY:
        print("请先设置环境变量 OPENAI_API_KEY 再运行。")
        sys.exit(1)

    # 初始化客户端；BASE_URL 为 None 时 SDK 会使用官方默认地址
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL) if BASE_URL else OpenAI(api_key=API_KEY)

    print("=" * 60)
    print("最简单的 Agent 已启动。输入 exit / quit 退出。")
    print("可以试试这些问题：")
    print("  - 现在几点？")
    print("  - 当前目录下有哪些文件？")
    print("  - 帮我读一下 README.md 的内容。")
    print("=" * 60)

    while True:
        try:
            user_input = input("\n你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            print("再见！")
            break

        answer = run_agent(user_input, client=client, verbose=True)
        print(f"\nAgent: {answer}")


if __name__ == "__main__":
    main()
