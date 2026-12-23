<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
    <img src="assets/logo-light.svg" alt="Chrysa Logo" width="72" height="72">
  </picture>
</p>

<h1 align="center">Chrysa</h1>

<p align="center">轻量、可扩展的 Agent Runtime 内核。</p>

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
        runner = AgentRunner(
            model,
            system_prompt="你是一个简洁准确的助手。",
            store=store,
            tools=[add],
        )
        result = await runner.run_to_completion("session-1", "19 + 23 等于多少？")
        print(result.assistant_message)

asyncio.run(main())
```

## 本地开发与验证

```bash
uv sync --all-extras --all-groups
uv run ruff check .
uv run --all-extras pytest
```
