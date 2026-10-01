# DataOS 系统架构

DataOS 采用四层架构，通过环境数据连接任务执行和系统演化两条工作流。
部署坐标、模型、任务和预算从 `configs/` 读取；这里不复制某台机器的配置。

## 四层架构

| 层 | 实现位置 | 职责 |
| --- | --- | --- |
| Agent Layer | `src/dataos/agent/`、`src/dataos/prompt/`、`src/dataos_agent/` | Leader、Evolver、Worker、Maintainer 的调用与协作 |
| Pipeline Layer | `src/dataos/pipeline/` | 版本化 Task Plan、Evolution Plan、Maintenance Plan，以及交接和决策契约 |
| Runtime Layer | `src/dataos-tools/`、`src/operator/`、`configs/` | 数据处理、训练、评测、作业提交与状态查询，执行任务协议 |
| Environment Data Layer | `src/dataos/environment/` | 注册资源和执行记录，建立依赖与版本关系，提供 trace、inspect、analyze |

`src/dataos/harness/` 保存不可变的 harness 快照：各角色的完整提示词、调用设置，以及
候选算子和 pipeline 文件。候选快照与 active 指针分开保存；登记候选不会自动启用它。

以上代码位于同一仓库。`dataos-tools` 和 `dataos-operator` 是 uv workspace 中的独立
发行包，便于在执行环境中安装。`src/dataos_agent/` 是 provider 中立的 code-agent CLI
驱动层，支持按部署选择原生 LLM provider。

## 四个角色

| 角色 | 决策或执行范围 | 交付物 |
| --- | --- | --- |
| Leader | 规划任务、解释任务结果、提出有证据引用的改进问题 | 任务计划、任务复盘、EvolutionIssue |
| Evolver | 提出诊断问题、设计 Data/Model/Harness 修订与验证、选择采用或保留 | Evolution Plan、EvolutionDecision |
| Worker | 实现任务或候选修订，执行所需数据/训练/评测和诊断工作 | 原生产物、report.json、诊断与执行记录 |
| Maintainer | 组织新记录、建立关联、维护历史版本与缺失来源信息 | Maintenance Plan、持久引用及关系 |

Python 编排器负责预算、计划校验、持久化、冻结评测，以及应用已经记录的选择决策。
LLM 输出必须通过结构化输出契约和仓库侧校验，才能改变持久状态。

活动角色由 `agent/backend.py` 中的 `_BLOCKS` 定义，提示词目录统一使用 `leader`、
`evolver`、`worker`、`maintainer`。Worker 的初始调查上下文位于 `worker/recon/context/`，
调用模板为 `worker/turn/recon` 与 `worker/turn/recon_resume`。
环境证据在接口中使用 `environment_data`。

## 任务执行与系统演化

```mermaid
flowchart TD
    E[(Environment Data)] --> L[Leader: Task Plan]
    L --> W[Worker: Data / Training / Eval]
    W --> M[Maintainer: Registration / Association / Versioning]
    M --> E
    L -->|问题、证据引用、目标| V[Evolver: Analysis / Revision / Validation]
    E --> V
    V --> C[Worker: 实现并验证候选]
    C --> S[Evolver: 检查性能与诊断观察]
    S --> A[Worker / 编排器: 应用 adopt 或 retain]
    A --> M
```

任务工作流由 `agent/loop.py` 的 `run_auto()` 执行。`agent/research.py` 将任务计划、
执行结果、系统组件引用和维护边界连接起来。Worker 通过 Runtime Layer 执行
`data → train → eval → report.json`，返回原生产物与执行记录。

当 Leader 的复盘包含 `EvolutionIssue` 时，Evolver 读取持久环境记录，形成 Analysis
Spec。诊断得到的证据支持 Revision Spec 和 Validation Spec；候选验证作为一个正常的、
消耗任务预算的实验执行。选择记录和执行结果分别登记，成功执行不会自动等于采用。

## 计划契约与固定引用

`pipeline/schemas.py` 实现三种计划：

- Task Plan：Data Spec、Training Spec、Eval Spec，标明来源、操作依赖、起始模型、
  训练设置和固定评测协议。可以引用已有数据或模型，执行剩余阶段。
- Evolution Plan：Analysis Spec 记录问题、证据来源和期望观察；Revision Spec 记录
  parent variant、diagnosis、支持证据、组件变更、可复用方法和候选任务；Validation
  Spec 在执行前声明比较引用、诊断观察和选择条件。
- Maintenance Plan：Registration、Association、Versioning Specs 描述要登记的对象、
  横向/纵向关系，以及新组件版本与历史版本、修改执行的关系。

持久环境引用使用 `object_id@vN`，例如 `task.n0001@v1`。数据、模型、harness 分别使用
固定组件引用；路径和 URL 是访问位置，不代替版本身份。计划版本修改后保留此前版本。
交接包含计划版本和请求的操作。

计划中的期望输出不代表实际产物。实际组件、输入、输出、配置、观测和失败应由 Worker
报告并独立记录；缺失信息显式列为 `missing_provenance`，不能从计划推断成已执行事实。

## Environment Data 与复用

`EnvironmentStore` 使用 SQLite 保存不可变记录和追加关系。相同记录可解析到现有版本；
变更的描述形成新版本，历史记录保留。关联从结果指向已记录的依赖，支持沿着评测、
模型、训练与数据处理记录追踪来源。

访问接口包括：

```bash
python -m dataos.environment --root <environment-root> list
python -m dataos.environment --root <environment-root> inspect task.n0001@v1
python -m dataos.environment --root <environment-root> trace task.n0001@v1
python -m dataos.environment --root <environment-root> analyze eval.n0001@v1 --field observations.score
```

大型数据集、checkpoint 和原始日志保留在原生位置，通过访问引用读取。不可变的记录
描述并不保证它引用的外部文件永远不变；harness 快照则复制文件并校验内容摘要。
`analyze` 对已记录字段做比较，不把相关关系升级成因果证明。

## 评测、预算与选择

评测协议在 run 开始时固定。任务可以使用协议允许的采样设置；不同协议或样本规模的
分数不能直接用于采用决策。PTB 使用墙钟预算，Curation-Bench 使用官方 iteration 预算；
其固定训练配方、root 模型初始化和失败 iteration 消耗规则继续由任务契约约束。
PTB 的已用时间在恢复时继续累计，实际排队区间合并后扣除。崩溃恢复最多保守计入一个
20 秒心跳间隔；正常暂停后的停机时间不计入。Curation 最终选择八项归一化均分最高的
同一检查点；PTB 使用 Leader 明确选择的产物，并检查提交路径，缺失时记录失败参考结果。

恢复 Worker 原生会话时，先从 Codex 会话元数据、已保存的 `agent_workspace` 或角色
缓存中定位原工作目录；找到后用当前 Harness 刷新角色上下文，再续接会话。无法定位或
原目录不可用时，启动新 Worker 会话继续持久任务状态，并保存 `previous_session_id`。
恢复仍校验已冻结的任务与评测协议，协议变化会被拒绝。

`validate_decision()` 检查决策使用声明过的 plan、comparison 和 protocol 引用，并要求
采用前具有实际 candidate 和评测证据。所有必需的性能条件与诊断条件都要通过；仅有
更高总分不足以绕过诊断条件。运行时还要解析引用并检查候选和比较对象的实际评测。
诊断结论属于有证据支持的解释，可能仍存在不确定性。
