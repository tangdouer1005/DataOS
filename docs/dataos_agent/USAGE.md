# dataos_agent 使用指南

一套接口罩住多个**成品 code-agent CLI**（claude code / kimi / qwen …）。换一家只改 `provider=`。
参数与返回契约见 [API 参考](API.md)。
DataOS Agent Layer 的 Leader、Evolver、Worker、Maintainer 共用这个驱动接口；角色身份由
调用方的提示词和契约决定，初始调查属于 Worker 操作。

## 前提
- 目标 CLI 已装且**已登录**：`claude` / `kimi` / `qwen` / `codex`（认证走各 CLI 自己的本地登录，本包不管 key）。
- 在 DataOS 根目录运行 `uv sync` 安装。后端通过已安装 CLI 的子进程调用。

## 一次性：`query`
```python
from dataos_agent import query

r = query("Reply with exactly: OK", provider="claude", tools=False)
print(r)                 # 'OK'（__str__ = 最终文本）
print(r.status, r.usage.total_tokens, r.usage.cost_usd, r.session_id)
```

`query` 参数 = `AgentConfig` 字段：`provider` `model` `instructions` `effort`
`tools(bool|list)` `workspace` `max_steps` `permission` `extra`，外加 `schema=`。

## 结构化输出：`schema=`
```python
from pydantic import BaseModel
class Plan(BaseModel):
    name: str; steps: int

r = query('Output ONLY JSON: {"name":"exp","steps":3}', provider="claude", schema=Plan)
print(r.data.name, r.data.steps)
```
可移植：指示 agent 把结果写成 JSON（文本或 workspace 文件），本包解析+校验，不合规抛 `OutputParseError`。

## 交互 / 多轮：`Client`
```python
from dataos_agent import Client
import asyncio

async def main():
    async with Client(provider="kimi", workspace="./ws") as c:
        async for ev in c.stream("列出当前目录并说明"):
            print(ev.type, ev.text or ev.name)     # text | tool_use | tool_result | done
        print(c.result.status, c.result.files)
        await c.run("再压缩成一句话")               # 自动续接同一会话(resume)
asyncio.run(main())
```

## 工具策略 `tools`
- `tools=False` → 不启用原生工具
- `tools=True` → 启用后端支持的原生工具
- `tools=["Bash","Read"]` → 白名单

工具开关与角色命名分开；按当前 Harness 的角色调用设置解析，权限另由 `permission` 控制。

## 返回 `Result`
`text` · `data`(结构化) · `files`(workspace 产物) · `status`(done|max_steps|timeout|disconnected|error|refused) · `error` · `usage`(input/output/total + cost) · `steps` · `session_id`。

## 加一个新 provider
新增 `src/dataos_agent/providers/<name>.py`：一个 `CliSpec` 子类（`bin` + `build_argv` + `parse_line`，可选 `finalize`）并 `register()`；在 `providers/__init__.py` 的列表里加名字。核心零改动。

## 后端事件
- **claude / qwen** 共用同一套 Claude-Code stream-json mapper。
- **kimi** 的 stream-json 不报 token usage（`usage` 为 0），session_id 从 stderr 提取。
