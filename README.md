# Agent-Study

一个**从零开始**实现的最简单 Agent，用来学习：

- Python
- OpenAI API
- Function Calling
- JSON Schema

> 不依赖任何 Agent 框架（没有 LangChain、没有 LlamaIndex、没有 AutoGen），
> 自己手写 Tool Calling 主循环，**完整流程只有不到 200 行代码**。

---

## 一、整体流程

```
用户输入
    ↓
LLM 思考 ──── 不需要工具 ──→ 直接回答
    │
    ↓ 需要工具
调用工具（本地 Python 函数）
    ↓
返回结果给 LLM
    ↓
LLM 继续思考 → 直到给出最终答案
```

## 二、项目内置的三个工具

| 工具名 | 作用 |
| --- | --- |
| `query_current_time` | 查询当前时间 |
| `list_directory`     | 查看目录下的文件 |
| `read_file`          | 读取文本文件内容 |

## 三、代码结构

```
.
├── tools.py          # 工具的 Python 实现 + JSON Schema 描述
├── simple_agent.py   # Agent 主循环（核心学习文件）
├── requirements.txt
├── .env.example
└── README.md
```

## 四、运行

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置 API Key
export OPENAI_API_KEY=sk-xxxxx
# 可选：使用国内兼容服务
# export OPENAI_BASE_URL=https://api.deepseek.com/v1
# export OPENAI_MODEL=deepseek-chat

# 3. 启动
python simple_agent.py
```

试试这些问题：

- 现在几点？
- 当前目录下有哪些文件？
- 帮我读一下 README.md 的内容。
- 看看 tools.py 里都写了什么？

## 五、学习重点（按文件阅读顺序）

1. **`tools.py`** —— 先看这里，理解：
   - 普通 Python 函数怎么变成"工具"。
   - JSON Schema 怎么描述参数（`type` / `properties` / `required`）。
   - 工具注册表 `TOOL_REGISTRY` 怎么把"工具名"映射回函数对象。

2. **`simple_agent.py`** —— 核心循环：
   - `messages` 列表的四种 role：`system` / `user` / `assistant` / `tool`。
   - `client.chat.completions.create(..., tools=..., tool_choice="auto")` 的使用。
   - 如何从 `response.choices[0].message.tool_calls` 解析出工具调用。
   - 如何把工具执行结果以 `role="tool"` 消息塞回对话。
   - 用 `MAX_TOOL_ROUNDS` 防止死循环。

## 六、可以继续扩展的方向

- 增加更多工具（写文件、调 shell、查天气、SQL 查询...）
- 加入 `system` 之外的"记忆"机制（长期记忆 / 向量检索）
- 把 print 输出换成流式输出（`stream=True`）
- 把单轮变成多轮对话（保留 `messages` 到下次输入）
- 加上工具调用的人类确认（Human-in-the-loop）
