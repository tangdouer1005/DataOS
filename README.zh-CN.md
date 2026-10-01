# DataOS

**由环境数据驱动的递归自改进系统**

DataOS 通过持久环境数据连接任务执行与系统演化，持续保存数据集、模型、计划、执行、诊断和
决策的版本及依赖关系，并依据这些证据改进数据、模型和代理 Harness。

[English](README.md) · [系统架构](docs/ARCHITECTURE.md) ·
[运行指南](docs/architecture/agent_autorun.md) · [配置契约](configs/CONTRACT.md)

## 系统架构

| 层 | 职责 | 实现 |
|---|---|---|
| Agent Layer | Leader 规划任务并选择输出；Evolver 诊断并选择修订；Worker 执行；Maintainer 维护证据 | `src/dataos/agent/`、`src/dataos/prompt/` |
| Pipeline Layer | 版本化 Task、Evolution、Maintenance Plans，以及交接和选择决策 | `src/dataos/pipeline/` |
| Runtime Layer | 数据算子、训练、评测、作业提交和 Harness 应用 | `src/dataos-tools/`、`src/operator/`、`src/dataos/harness/` |
| Environment Data Layer | 资源注册、关联、不可变版本及 trace/inspect/analyze | `src/dataos/environment/` |

任务工作流负责计划、执行、记录和审阅实验。演化工作流追溯证据、诊断问题，提出 Data/Model/Harness
修订，在固定任务协议下验证，并记录采用或保留决定。候选执行与采用是两个独立操作，失败及未采用的
尝试保留为后续研究证据。

Harness 快照包含角色提示词、工具设置、算子及管线文件。候选版本与活动版本分开暂存；采用后，
后续代理调用从选定快照解析配置。

## 安装与运行

需要 Python >=3.11、[uv](https://docs.astral.sh/uv/)、已安装并登录的代码代理 CLI，以及包含目标模型、
数据和任务工具的执行环境。代理后端支持 Codex、Claude、Kimi 和 Qwen。GPU 作业可在本地运行，
也可通过配置好的 SSH/Slurm 等远程执行环境提交。

```bash
uv sync
cp -r configs/environments/example-slurm configs/environments/my-cluster
cp configs/runs/example-paper-posttrainbench.json configs/runs/my-run.json
```

填写部署坐标、模型与数据路径、执行资源和代理后端，然后启动或恢复运行：

```bash
uv run dataos configs/runs/my-run.json
uv run dataos configs/runs/my-run.json --resume
```

环境契约声明机器能力，任务契约固定 benchmark 及训练/评测归属，运行 JSON 提供输入、资源和预算。
数据配方及修订策略保存在计划中。实时监控展示实验树、阶段进度和代理轨迹；`monitor_port: 0` 关闭服务。

## 复现设置

| 设置 | PostTrainBench | Curation-Bench |
|---|---|---|
| 输入数据池 | 去污染后的固定 103 源数据池 | LLaVA-665K |
| 目标模型 | Qwen3-1.7B-Base、Qwen3-4B-Base、SmolLM3-3B-Base、Gemma-3-4B-PT | LLaVA-1.5-7B、Qwen2.5-VL-3B-Instruct、SmolVLM-Base |
| 资源 | 1 张 H100、8 CPU | 1 张 A100，使用对应模型的固定训练配方 |
| 预算 | 每个模型/benchmark 10 小时，扣除调度排队 | 每个目标 10 次官方迭代 |
| 模型初始化 | 使用任务协议允许的父模型 | 每次迭代重置为原始目标模型权重 |
| 评测 | 固定全量 benchmark | 同一检查点的固定八项评测协议 |
| 最终输出 | Leader 明确选择的合格检查点 | 八项归一化均分最高的检查点 |

PTB 使用 `configs/runs/example-paper-posttrainbench.json`，分别在 GSM8K、AIME 2025、HumanEval、
BFCL、GPQA Main、HealthBench 和 ArenaHard-Writing 上运行各目标模型。设置
`budget.time_hours: 10`、`budget.eval_samples: -1`、1 GPU/8 CPU 和 `agent.effort: medium`。
Curation 使用 `configs/runs/example-curationbench.json`，每次迭代选择恰好 10,000 条记录，设置
`budget.iterations: 10`、1 GPU 和 medium 研究代理推理档位；judge 使用 Qwen3.5-27B、4 个 API worker。

执行环境需要准备指定硬件、目标检查点、评测参考数据、冻结评测器及任务训练环境。Curation 还需固定
外部 harness 版本及映射数据、模型、评测资产的 profile。数据版本、模型身份、生成与评分参数、研究代理
设置应与论文协议一致；配置中的路径及资源应描述实际部署。

### PTB 数据去污染

离线 JSONL 工具递归归一化记录中所有文本字段，并移除与评测参考共享连续 13-token 片段的记录。
非空短记录使用整条记录的文本哈希。哈希采用 BLAKE2b64；重叠比例超过 3% 或剩余不足 1,000 条的
数据源不纳入最终数据池。

```bash
uv run python -m dataos.data.decontamination \
  --reference gsm8k=/data/references/gsm8k.jsonl \
  --reference aime2025=/data/references/aime2025.jsonl \
  --reference humaneval=/data/references/humaneval.jsonl \
  --reference bfcl=/data/references/bfcl.jsonl \
  --reference gpqamain=/data/references/gpqamain.jsonl \
  --reference healthbench=/data/references/healthbench.jsonl \
  --reference arenahardwriting=/data/references/arenahardwriting.jsonl \
  --pool-manifest /data/pool_sources.json --output /data/filtered-pool
```

数据池 manifest 的 `sources` 数组声明源名称、JSONL 路径和上游元数据。输出记录输入/输出内容哈希、
重叠计数及排除原因。过滤后的 JSONL 文件需转换为执行环境配置的数据池格式。

## 环境数据与研究继承

环境数据位于 `workspace/_environment/<project>/`。`task.n0002@v1` 这类引用指定不可变记录版本，
数据集、检查点和原始日志的原生存储位置另行保存。

```bash
uv run python -m dataos.environment --root /path/to/store list
uv run python -m dataos.environment --root /path/to/store trace task.n0002@v1
uv run python -m dataos.environment --root /path/to/store inspect task.n0002@v1
uv run python -m dataos.environment --root /path/to/store analyze eval.n0002@v1 --field observations.score
```

将研究证据及采用的 Harness 快照继承到新的目标环境：

```bash
uv run python -m dataos.environment.transfer \
  --source /path/to/source-store \
  --destination /path/to/new-workspace/_environment/new-project \
  --namespace source-research
```

目标运行需配置自己的初始模型及输入。继承保留带命名空间的记录和来源关联；原生数据集与检查点仍通过
引用访问。模型权重、代理会话和源运行的当前任务状态不随研究证据转移。
