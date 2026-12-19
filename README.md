# Chrysa

轻量、可扩展的 Python（`>=3.11`）Agent Runtime 内核。

## 安装

```bash
pip install chrysa
```

按需安装可选后端：

```bash
pip install "chrysa[sqlite]"
pip install "chrysa[postgres]"
pip install "chrysa[encryption]"
```

## 快速开始

```python
import asyncio
from chrysa import AgentRunner, AnyLLMClient, SqliteSessionStore, tool

@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

async def main() -> None:
    model = AnyLLMClient(provider="openai", model="gpt-5")
    async with SqliteSessionStore("sessions.db") as store:
        runner = AgentRunner(model=model, store=store, tools=[add])
        result = await runner.run_to_completion("thread-1", "19 + 23 等于多少？")
        print(result.assistant_message)

asyncio.run(main())
```

## 文档网站

面向使用者的完整文档位于 [`website/`](website/)（基于 Fumadocs + Next.js）：

```bash
cd website
npm install
npm run dev
```

## 本地开发与验证

```bash
uv sync --all-extras --all-groups
uv run ruff check .
uv run pytest
```
