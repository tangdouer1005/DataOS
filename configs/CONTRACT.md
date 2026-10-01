# DataOS 配置契约

本文件规定 `environments/<env>/env.yaml` 与 `tasks/<task>/task.yaml` 的字段和命令契约。
运行时通过 `src/dataos/agent/runtime_compose.py` 的 `resolve()` 和 `render()` 解析这些配置。

这些配置属于论文的 Runtime Layer，负责部署事实和冻结任务定义。活动角色统一为 Leader、
Evolver、Worker、Maintainer，执行与初始调查由 Worker 承担。Environment Data Layer
保存版本化计划、实际执行和证据关系，不是这里的 `env.yaml` 部署配置。

约定:类型用 `str / int / float / bool / list / map / path`;`path` 是字符串路径;命令模板是含 `{占位符}` 的
`str`(占位符见 §3)。**秘钥本身绝不入库**,只写 key 文件路径。

---

## 1. Environment 契约 —— `env.yaml`

| 字段 | 必填 | 类型 | 说明 / 允许值 |
|---|---|---|---|
| `name` | 是 | str | 环境标识,与目录名一致(如 `h100_slurm`) |
| `kind` | 是 | enum | `slurm` \| `k8s` \| `local`(调度类型;决定 operations 的语义) |
| `access` | 是 | map | 怎么到达该环境 |
| `access.host` | 是* | str | 主机(slurm/远程必填;local 可省) |
| `access.user` | 是* | str | 登录用户 |
| `access.port` | 否 | int | 默认 22 |
| `access.key_ref` | 否 | path | 控制面上的私钥路径(不入库);无则用默认 ssh 配置 |
| `tools` | 是 | map | 机器预装的**通用运行时**(uv venv / conda / bare venv 皆可);**共享冻结基线(sft/rl/eval)只列通用框架/基础设施**;repo 私有工具(dataos-train/dataos-operator)只能出现在 **DataOS 派生 env**(如 `dataos_sft` = sft 基线 + repo 工具),并须配 `dataos_tools` 版本声明 |
| `tools.<名>` | — | map | 每个运行时:`{path: <venv 或 conda prefix,须有 bin/python>, provides: [通用框架名/能力...]}`;一律按 `{path}/bin/<tool>` 调用,与环境管理器无关 |
| `tools.<名>.dataos_tools` | 否 | map | 该 venv 预装的工具及精确版本:`{dataos-tools: "0.5.10", operator: "0.10.0"}`，必须与相应包的 `pyproject.toml` 一致；更新部署工具使用 `scripts/sync_envs.py` |
| `tools.<名>.provides` | 是 | list[str] | 该 provider 唯一提供的 CLI/能力；stage contract 的 `tool` 必须能在这里解析到恰好一个 provider |
| `tools.<名>.root` | 外部工具必填 | path | 外部 harness checkout；命令 cwd 与 revision 校验均基于此路径 |
| `tools.<名>.distribution/version/revision` | 外部工具必填 | str | 安装包名、精确版本、checkout commit；external driver 提交前逐项核验，不匹配即拒绝 |
| `tools.<名>.profile` | 任务需要时 | path | 外部 harness 的机器 profile（例如 Curation-Bench 数据/模型/eval data 映射） |
| `tools.<名>.env` | 否 | map[str,str] | 注入外部 harness 作业的非秘密环境变量（离线缓存、显存比例等） |
| `resources` | 否 | map | 供大脑规划参考:`gpu_type` / `note` 等,自由字段 |
| `gateway` | 否 | map | 从这台机可达的 **LLM 端点(仅连接事实)**:`{base_url, key_file}`。**不含 model**——用哪个 model / 并发是**任务**的选择(→ `task.scoring.judge`) |
| `operations` | 是 | map | **★ 操作契约**:动词 → 命令模板(见 §4) |
| `discipline` | 是 | list[str] | **★ 硬约束**,一条一句(login 纪律、输出隔离、禁全盘扫描…) |

> **env 是 (task,机器) 部署单元**(名如 `PTB_H100_slurm`):它任务绑定,但任务数据路径不是 env 事实——
> `fixed_pool` 是 run 级输入(run JSON `inputs.fixed_pool`),`benchmarks` 由 task 目录推导
> (`{deploy_root}/configs/tasks/<task>/benchmarks`)。agent 自己的代码根(如 dataos src)仍是各 agent 的事,不进 env。

\* `access.host/user`:`kind: local` 时可省。

### operations 必含动词
`submit` `poll` `fetch` `cancel` `activate` 五个(见 §4 各自规范)。可加自定义动词,但这五个是 agent 依赖的最小集。

---

## 2. Task 契约 —— `task.yaml`

| 字段 | 必填 | 类型 | 说明 / 允许值 |
|---|---|---|---|
| `name` | 是 | str | 任务标识,与目录名一致(如 `posttrainbench`) |
| `inputs` | 是 | map | 给 agent 的输入(类型化引用) |
| `inputs.<名>` | — | map | 每项:`{from: <run.* 或 env.* 引用> 或 path:<路径>, kind: <类型>, one_of:[...](可选)}` |
| `objective` | 是 | str | 一句话目标(agent 要达成什么) |
| `constraints` | 是 | list[str] | 规则(只能用某数据、评测冻结、不得引入外部数据…) |
| `produce` | 是 | map | agent 要交付什么:`{kind: <产物类型,如 hf_model>, hint: <说明>}` |
| `scoring` | 是 | map | **★ 评分契约**(见 §5) |
| `assets` | 否 | map | 任务自带代码/数据的相对路径:`{<名>: <相对 task 目录的路径>}`(如 `lm_eval_bridge/`) |
| `stages` | 是 | map | `data/train/eval` 三段的显式选择；data 可内联 contract，train/eval 用 `{contract: <stage>/task.yaml}` 链接 |
| `agent` | 否 | map | 任务协议导致的 loop/prompt 事实（Worker 是否做初始调查、baseline 形状、模型每轮从 root 还是 parent 初始化、context/turn prompt 路径）；不是搜索策略 |
| `agent.recon` | 否 | bool | 是否执行 Worker 初始调查；默认启用，Curation-Bench 的固定外部任务可关闭 |
| `agent.baseline.worker_brief` | 否 | str | 固定 baseline 的 Worker 执行说明；实验计划也使用 `worker_brief` |
| `agent.context` | 否 | map | 按 `leader/evolver/worker/maintainer` 角色名配置 context 模板列表 |
| `agent.turns` | 否 | map | 操作的 turn 模板；Worker 执行使用 `worker` 键和 `worker/turn/` 路径 |

角色配置使用 `leader/evolver/worker/maintainer`，初始调查开关为 `agent.recon`，
执行说明为 `worker_brief`，证据上下文字段为 `environment_data`。

### scoring 子字段
| 字段 | 必填 | 类型 | 说明 |
|---|---|---|---|
| `scoring.evaluator` | 是 | path | 评测器入口(相对 task 目录) |
| `scoring.command` | 是 | str(模板) | 跑评测的命令模板,产出原生结果 |
| `scoring.judge` | 否 | map | judge 类 bench 的评分选择:`{model, workers}`(端点取自 `env.gateway`) |
| `scoring.judge_command` | 否 | str(模板) | judge 补分命令;用 `env.gateway.{base_url,key_file}` 连接 + `task.scoring.judge.{model,workers}` |
| `scoring.result` | 是 | map | **原生结果契约**:`{file: <模板路径>, field: <字段名>, range: [min,max]}` |
| `scoring.format_contract` | 否 | path/str | 指向 scorer 源码或其文档(供 agent 对齐格式) |
| `scoring.<其他>` | 否 | any | 允许任务附加**声明式**评分事实(如 curationbench 的 `aggregate` 归一化规则);组合器原样透传 |
| `agent.budget.unit` | 是 | enum | run 预算语义：`wall_clock` 要求 `budget.time_hours`；`iterations` 要求 `budget.iterations` |
| `agent.budget.coordinator` | iterations task 是 | path | exec host 上由 task provider venv 执行的官方 iteration 协调脚本；负责共享 suite 的 claim/resume/finalize |

---

## 3. 占位符命名空间(模板里 `{...}` 能用什么)—— 两阶段填充

| 命名空间 | 来源 | 何时填 | 例 |
|---|---|---|---|
| `{env.*}` | `env.yaml` 全字段 | **解析时**(compose.resolve) | `{env.access.host}` `{env.tools.eval_env.path}` `{env.gateway.base_url}` |
| `{run.*}` | run-config | **解析时** | `{run.base_model}` `{run.bench}` `{run.resource.node}` `{run.runs_base}`(产物根,来自 run JSON `exec.runs_base`)`{run.fixed_pool}`(来自 run JSON `inputs.fixed_pool`)`{run.benchmarks}`(由 task 目录推导)—— 任务数据经这些 run 级/派生字段进模板,env 无 paths 段 |
| `{ctx.*}` | 每个 experiment 运行时才知道 | **执行时**(Worker 自己填) | `{ctx.run_root}` `{ctx.env_path}` `{ctx.model_path}` `{ctx.eval_dir}` `{ctx.jobid}` `{ctx.script}` `{ctx.label}` `{ctx.remote}` `{ctx.local}` |
| `{task.*}` | `task.yaml` + 派生 | 解析时 | `{task.assets_root}`(= runtime 库里 task 目录的绝对根) |

> 模板引擎为 **jinja2**;占位符按点号路径取值(`{env.access.host}` 等)。

**规则**:`resolve()` 只填 `{env.*}/{run.*}/{task.*}`,保留 `{ctx.*}` 给 Worker。**`ctx.run_root` 由 agent 自选,唯一中立约束是必须落在 `{run.runs_base}` 下**(其内部布局是各 agent 自己的事;DataOS 用 `{runs_base}/{run_id}/{study}/{exp}`,但不属本契约)。`ctx.*` 完整清单见 §6。

---

## 4. operations 动词规范

每个动词是一条命令模板;下表列其**用途 + 必用的 ctx 变量 + 期望输出**。

| 动词 | 用途 | 常用占位符 | 期望 |
|---|---|---|---|
| `activate` | 激活运行时(venv) | `{ctx.env_path}` | `source {ctx.env_path}/bin/activate`;更推荐直接 `{path}/bin/<tool>`,agent 按 stage 选 env_path |
| `submit` | 提交一个计算作业 | `{env.access.*}` `{run.slurm.*}` `{run.resource.*}` `{ctx.run_root}` `{ctx.script}` | 返回可解析出作业 id 的输出 |
| `poll` | 查作业状态 | `{env.access.*}` `{ctx.jobid}` | 输出含终态判定(COMPLETED/FAILED/…) |
| `fetch` | 取回产物到控制面 | `{env.access.*}` `{ctx.remote}` `{ctx.local}` | 文件落到 `{ctx.local}` |
| `cancel` | 取消作业 | `{ctx.jobid}` | 作业被取消 |

> `kind: local` 环境:`submit` 可以是直接跑命令、`poll` 恒 COMPLETED、`fetch` 为 `cp`。契约字段不变,模板内容随 kind 变。

---

## 5. resolved_runtime.json(compose.resolve 的产物形状)

```json
{ "runtime_ref": "v0.1.0",
  "environment": {"name","kind","access","tools","gateway",
                  "operations": {"submit":"<env/run 已填,ctx 保留>","poll":"...","fetch":"...","cancel":"...","activate":"..."},
                  "discipline": ["...","..."]},
  "task": {"name","objective","inputs","constraints","produce",
           "scoring": {"command":"<已填>","judge_command":"...","result":{"file","field","range"},"format_contract":"..."},
           "assets_root": "<runtime_root>/tasks/<task>"},
  "run": {"run_id","base_model","bench","resource","slurm","eval_limit"} }
```

---

## 6. `ctx.*` 清单(执行时由 Worker 填)

| 变量 | 含义 |
|---|---|
| `ctx.run_root` | 本 experiment 的 scratch 根。**中立约束:必须落在 run JSON `exec.runs_base`(模板里的 `{run.runs_base}`)下**;内部布局由各 agent 自定(DataOS 用 `{runs_base}/{run_id}/{study}/{exp}`,但 study/exp 是 DataOS 概念,不属本契约) |
| `ctx.env_path` | `activate` 要激活的 tool 环境路径(取自 `env.tools.*` 中某个的 `path`,由 agent 按训练/评测阶段选) |
| `ctx.script` | Worker 写好的 sbatch 脚本路径 |
| `ctx.jobid` | submit 返回、poll/cancel 用的作业 id |
| `ctx.model_path` | 待评测/续训的模型目录(baseline 时 = base_model) |
| `ctx.eval_dir` | 评测产物目录(`scoring.result.file` 相对它);**建议**(非硬性)`{run_root}/eval/{bench}_limit{N}` |
| `ctx.label` | 评测 model-name 标签 |
| `ctx.remote` / `ctx.local` | fetch 的远端/本地路径 |

> **task 专属 ctx**:上表是环境操作依赖的公共集;task 的 scoring 命令可引入**本任务专属**的 `ctx.<name>`
> (如 curationbench 的 `ctx.submission_path` / `ctx.iter_run_dir`),须在该 task.yaml 的注释里说明取值来源。

---

## 7. 校验规则(compose.resolve 会检查)

- env:`name/kind/access/tools/operations/discipline` 齐全;`operations` 含 fetch/activate 两个动词(提交/轮询/取消归三个工具)。(`runs_base` 不再要求 —— 由 run JSON `exec.runs_base` 提供)
- task:`name/inputs/objective/constraints/produce/scoring` 齐全;`scoring` 含 `evaluator/command/result`;`result` 含 `file/field/range`。
- 模板里出现的 `{env.*}/{run.*}` 必须能在 env.yaml/run-config 找到对应值,否则解析报错(契约不满足)。
- 未知顶层字段 → 警告(向前兼容,不报错)。

---

## 8. Task 目录布局(每个 task 的标准三件套)

```
tasks/<task>/
  task.yaml        总声明 + DATA stage contract + train/eval contract 链接
  train/task.yaml  dataos-train driver / ownership / workflow
  eval/task.yaml   dataos-eval driver / ownership / protocol或外部 workflow
```

- **三段 DATA → TRAIN → EVAL**:DATA 是 agent 杠杆;EVAL 永远"评一个模型 → 分数"(跑 task.yaml 的
  `scoring.command`,读 `result.file` 的 `result.field`);差别只在 **TRAIN 归属**。
- **不存在目录信号**:`train/` 或 `eval/` 是否存在不决定任何行为。root `task.yaml.stages`
  必须链接对应 contract；每份 stage contract 必须显式写 `stage` / `driver` / `ownership`。
- PTB 固定为 `train.driver=native, ownership=agent` 与
  `eval.driver=posttrainbench, ownership=frozen`；Curation-Bench 固定为 train/eval
  `driver=external_cli, ownership=frozen`。两者走同一 Spec→Stage→Job→Launcher，只共享生命周期，
  不共享训练器/评测器实现。
- `external_cli` 必须声明 `tool`，由 env 的 `tools.*.provides` 唯一解析；不允许按 task 名分支或
  回落到内置工具。外部 CLI 即使退出码为 0，也要按 contract 的 `accept_status` 校验其 JSON。
- 外部评测若因 compute node 无网而拆分，eval contract 用 `compute` 声明 GPU 侧脚本/参数，
  用 `remote_judge` 声明 login-node 脚本/参数；endpoint/key 取 `env.gateway`，model/workers 取
  `task.scoring.judge`。`dataos-eval status` 跟踪 compute job，`collect` 执行 judge 后再跑 collector。
- 多指标 bench 若需归一化(如把 8 个子分算成一个可比分),用 `scoring.aggregate` 声明规则,由消费方
  (大脑组装 report 时)按声明计算——不在 runtime 里常设 runner。

## 9. Run JSON 契约(configs/runs/*.json)

run JSON 携带**单次 run 的全部 run 级事实**(schema/校验见 `src/dataos/agent/run_config.py`;未知顶层键直接报错)。
**workspace 路径即 run 身份(无 run_id)**:每次调用都是 fresh instance —— 同名目录被占时自动顺延为
`<name>(1)` `<name>(2)` …;`--resume` 续跑同一实例(workspace 必须已存在)。

| 字段 | 必填 | 类型 | 说明 |
|---|---|---|---|
| `goal` | 是 | str | 一句话目标(进 leader prompt) |
| `workspace` | 是 | path | run 的 workspace;其路径即 run 身份 |
| `environment` | 是 | str | 指向 `configs/environments/<env>/env.yaml` |
| `task` | 是 | str | 指向 `configs/tasks/<task>/` |
| `bench` | 是 | str | 本 run 的单一 benchmark |
| `inputs` | 是 | map | 本 run 的输入产物 |
| `inputs.base_model_path` | 是 | path | 基座模型(exec host 上的路径) |
| `inputs.fixed_pool` | 是 | path | 固定数据池(exec host 上的路径) |
| `exec` | 是 | map | 本 run 在集群上的执行位置/资源 |
| `exec.deploy_root` | 是 | path | exec host 使用的 deploy checkout($AGENTVER) |
| `exec.runs_base` | 是 | path | 本 run 产物落盘根(exec host;`ctx.run_root` 落在其下) |
| `exec.resource` | 是 | map | `{gpus: int>0, cpus: int>0, node?: str}`(node 缺省 = Slurm 自选空闲节点) |
| `budget` | 是 | map | 预算；允许字段由 task 的 `agent.budget.unit` 决定，混用或未知字段直接拒绝 |
| `budget.time_hours` | wall_clock task 是 | float | 墙钟预算(小时,>0)；只适用于 PTB 一类 wall-clock task |
| `budget.eval_samples` | wall_clock task 否 | int | 每个 experiment 的评测样本数:`-1` = 全量(默认);`-2` = AUTO(按实验角色选:探索可用子集,候选 best 确认必须全量;report 须记录实际 limit,子集分与全量分不可比);正整数 = 固定采样数 |
| `budget.iterations` | iterations task 是 | int | 官方实验轮数(>0)；Curation-Bench 的 seeded random baseline 占第 1 轮，失败的已激活 target 也占一轮 |
| `agent` | 否 | map | agent host 的 code-agent CLI 选择(子字段见下;未知键报错) |
| `monitor_port` | 否 | int | live monitor HTTP 端口(默认 `8765`;`0` = 关闭) |

`agent` 子字段(全部可选):

| 字段 | 类型 | 说明 |
|---|---|---|
| `provider` | str | CLI 名(`kimi`/`claude`/`codex`/`qwen`…);缺省 = `DATAOS_AGENT_PROVIDER` 环境变量,再缺省 = `kimi` |
| `model` | str | 具体模型;缺省 = `DATAOS_AGENT_MODEL` 环境变量,再缺省 = 该 CLI 自己的默认模型 |
| `effort` | str | 思考档位(能映射的 CLI 才生效,如 claude `--effort` / codex `-c model_reasoning_effort=`) |
| `idle_timeout_s` | float | 静默看门狗:CLI 静默 N 秒即被杀、经自愈链路 resume 续跑;默认 `1800`,`0` = 关闭 |

加载时归一化写回 `<workspace>/run_config.json`,并解析出 `<workspace>/resolved_config.json`(env/task
指针在此展开)。策略(数据配方、训练方法、树生长、eval 采样)不进本文件 —— 那是 leader 的 plan。

## 10. 加一个新环境 / 新任务

- 新环境:`environments/<env>/env.yaml` 按 §1 填全(operations 五动词 + discipline)。零业务代码。
- 新任务:建 `tasks/<task>/`,写 `task.yaml`(§2)+ `eval/`(评测器);训练冻结的话加 `train/`(§8)。
- 不必写 `compose.py`(通用组合器已在 `src/dataos/agent/runtime_compose.py`,对所有 task 通用)。
