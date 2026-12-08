# LLM-CCL 实验流水线

公开的实验入口位于 `agent/scripts/llm-ccl/`，也可以从仓库根目录使用 `./llm-ccl.sh`。

主流程固定为：

```text
prepare
  -> 所有 case 使用 llm_elite + all 搜索
  -> 每个 case 选择最新成功 attempt 中 time_us 最小的有效候选
  -> 等全部搜索和筛选结束后，只 resim 每个 case 的 best 候选
  -> 可选：使用同一 case Config 调用原版 SyCCL solve，作为 baseline
  -> report
```

搜索失败的 case 不做 resim，但会出现在最终报告中。重复执行 `search` 时，成功 case 会跳过，失败 case 会创建新的 `attempt-NNNN`；成功 resim 也不会重复运行。

## 使用方法

在 `agent/` 下运行：

```bash
.venv/bin/python scripts/llm-ccl/run.py projects
```

完整运行一个项目：

```bash
.venv/bin/python scripts/llm-ccl/run.py run v100_dgx2_clos \
  --model hosted_vllm/deepseek-ai/DeepSeek-V4-Flash \
  --api-base http://127.0.0.1:8000/v1 \
  --with-syccl-solve \
  --jobs 4
```

`synthesize` 默认使用仓库内的 `syccl/build/synthesize`。如果使用其他构建，再显式传入
`--synthesize-bin /path/to/syccl/build/synthesize`。源码目录本身还不够；运行前可用
`test -x ../syccl/build/synthesize` 确认已经按照 SyCCL README 完成 SCIP/SCIPpp 依赖安装和编译。

也可以分阶段执行，适合中断后继续：

```bash
.venv/bin/python scripts/llm-ccl/run.py prepare v100_dgx2_clos \
--launch-id my-run

.venv/bin/python scripts/llm-ccl/run.py search \
  ../runs/llm-ccl/v100_dgx2_clos/my-run \
  --model hosted_vllm/deepseek-ai/DeepSeek-V4-Flash \
  --api-base http://127.0.0.1:8000/v1 \
  --search-timeout 7200 \
  --jobs 4

.venv/bin/python scripts/llm-ccl/run.py select \
  ../runs/llm-ccl/v100_dgx2_clos/my-run

.venv/bin/python scripts/llm-ccl/run.py syccl-solve \
  ../runs/llm-ccl/v100_dgx2_clos/my-run \
  --jobs 2 \
  --syccl-threads 4 \
  --syccl-config-template syccl_agents/config_templates/clos.json

.venv/bin/python scripts/llm-ccl/run.py resim \
  ../runs/llm-ccl/v100_dgx2_clos/my-run

.venv/bin/python scripts/llm-ccl/run.py report \
  ../runs/llm-ccl/v100_dgx2_clos/my-run
```

`syccl-solve` 与 LLM 搜索互不依赖，可以在 `prepare` 后立即运行，也可以与其他阶段分开调度。
它从每个 case 的 `config.json` 生成仅改写输出路径的 `syccl-solve/config.json`，防止并行 case
覆盖彼此结果。最终报告位于 bundle 的 `reports/report.json` 和 `reports/report.csv`，其中包含
`syccl_solve_status`、`syccl_solve_time_us`、`syccl_solve_output` 和失败原因。
续跑时，如果某个 case 已经有 `cases/<case>/syccl-solve/result.json`，该 case 会直接跳过，
并把 manifest 补成 `succeeded`。

需要替换原版 SyCCL solve 的配置模板时，在独立阶段使用
`--syccl-config-template /path/to/template.json`，或在完整流水线中与 `--with-syccl-solve`
一起传入同名参数。这个模板会作为 `syccl-solve/config.json` 的基础；每个 case 的
`coll`、`hosts`、`topo`、`host_links`、`link_spec` 会从 bundle 内的 case 配置写回，保证
实验规模、拓扑和链路参数不被 solve 模板误覆盖。

`--search-timeout` 按 case 生效，单位为秒。超时后会强制终止该搜索的完整进程树，包括另起
session 的 evaluator 和它启动的模拟器；manifest 中该 attempt 的退出码记录为 `124`。

## 首次超过 SyCCL / NCCL baseline 的时间

`time-to-beat` 会将以下三类 schedule 全部放到同一个 SyCCL config 下用 FlowSim-rs 评分：

- SyCCL `solve` 输出中的全部 algorithm（取最小 `rust_time_us`）；
- NCCL-like ring/tree compact baseline；
- `search.log` 中每条 `New best score` 对应的 LLM candidate。

不能直接把日志 score 和 SyCCL-config baseline score 比较：旧实验的搜索 config 与 SyCCL
config 可能有不同的带宽、延迟甚至 switch 数。该命令只用日志确定里程碑的发生顺序和时刻，
并找到对应 evaluator artifact，再用 SyCCL config 重跑 candidate。最终使用严格 `>` 判定，
即相同分数/时间只算持平，不算超过。

如果 bundle 内有 `cases/*/syccl-solve/config.json` 和 `result.json`，直接运行：

```bash
.venv/bin/python scripts/llm-ccl/run.py time-to-beat \
  ../runs/llm-ccl/v100_dgx2_clos/my-run
```

如果 baseline config/result 位于 bundle 外，可重复传入自己生成的
`--case-metadata-csv`，通过 `case_id` 合并 `syccl_config` 和 `syccl_result`。

输出为 `reports/time_to_beat.json`、`reports/time_to_beat.csv` 和可续跑的
`reports/time-to-beat-artifacts/`。`first_exceed_search_seconds` 从日志第一条带时间的记录开始，
不包含 case 在线程池中的排队；`first_exceed_attempt_seconds` 从 manifest 的
`attempt.started_at` 开始，包含排队时间。

论文中的最终首次达标统计使用 candidate config 下的 SyCCL resim，不能把本命令的
FlowSim-rs / SyCCL-config 结果直接当作论文测量值。历史实验报表未纳入本仓库。

## Ablation 开关

搜索阶段默认仍是 `llm_elite + all`。新增两个实验级快捷开关：

```bash
# Ablation 1: full-history / no elite curation
.venv/bin/python scripts/llm-ccl/run.py search \
  ../runs/llm-ccl/v100_dgx2_clos/my-run \
  --model hosted_vllm/deepseek-ai/DeepSeek-V4-Flash \
  --api-base http://127.0.0.1:8000/v1 \
  --ablation-full-history

# Ablation 2: score-only feedback
.venv/bin/python scripts/llm-ccl/run.py search \
  ../runs/llm-ccl/v100_dgx2_clos/my-run \
  --model hosted_vllm/deepseek-ai/DeepSeek-V4-Flash \
  --api-base http://127.0.0.1:8000/v1 \
  --ablation-score-only-feedback
```

`--ablation-full-history` 会：

- 将 `llm_policy_pool_size` 至少设为 `max_generations + 1`；
- 给 SimpleTES 传入 `--llm-elite-auto-accept`，每个非重复 batch winner 都进入 elite pool，不再由 LLM 决定 add/replace/reject；
- 将 `restart_every_n` 设到搜索轮数之后，避免搜索中途清空 elite pool。

`--ablation-score-only-feedback` 会：

- 传入 `--disable-failure-patterns`；
- 传入 `--disable-profile-data`，隐藏 `bottleneck_profile/profile_data` 等 profile 字段；
- 设置 `SYCCL_EVALUATOR_SCORE_ONLY=1`，成功 metrics 只保留 `combined_score` 和 `validity`；
- 传入 `--disable-reflection`，避免 reflection 把 profile 派生信息重新写回上下文。

底层开关也可以单独组合使用：`--disable-failure-patterns`、`--disable-profile-data`、
`--llm-elite-auto-accept`、`--restart-every-n N`。

## Config 应该在哪里修改

不要把手工修改 bundle 中生成的 `cases/*/config.json` 当作长期配置方式；重新 `prepare` 时不会复用这些修改。

- GPU 数、host/NIC/switch 数、collective、消息量、带宽和延迟：修改项目的 TopoDSL 模板及
  `llm_ccl/projects/*.py` 中的 case/scale 定义。
- SyCCL 的 `solver`、`prune` 和 `algo_solve` 参数：修改
  `agent/syccl_agents/config_templates/clos.json` 或 `multirail.json`。如果只想对一次
  SyCCL baseline solve 使用不同模板，给 `run.py syccl-solve` 或
  `run.py run --with-syccl-solve` 传 `--syccl-config-template`。
- `algo_solve.solve_output` 和 `sketch.sketch_path` 无需手填；`syccl-solve` 会为每个 case
  自动设置隔离后的绝对路径。

当前模板已经包含原版 SyCCL `solve` 必需的 `solver.mip_config`、`sketch`、`prune` 和
`algo_solve` 段。老 bundle 是按旧模板生成的，若缺少这些字段，请重新执行 `prepare`。

## 添加新的实验项目

不需要修改中央 registry。只需要：

1. 准备 TopoDSL 模板、instruction 模板和带有 `EVOLVE-BLOCK` 的初始程序。
2. 在 `llm_ccl/projects/` 下新增一个 Python 文件。
3. 在该文件中导出名为 `PROJECT` 的 `ExperimentSpec`。

最小示例：

```python
from pathlib import Path

from llm_ccl.models import ExperimentSpec, LayerShape, ScaleSpec, case_matrix


TEMPLATE_ROOT = Path("/absolute/path/to/templates")

SCALE = ScaleSpec(
    "8hosts-64gpu",
    64,
    (
        LayerShape(1, group_num=8, node_num=8),
        LayerShape(2, group_num=64, node_num=1),
    ),
)

PROJECT = ExperimentSpec(
    name="my_new_project",
    topology_template=TEMPLATE_ROOT / "topology.py",
    instruction_template=TEMPLATE_ROOT / "prompt.txt",
    initial_program=TEMPLATE_ROOT / "initial_program.py",
    cases=case_matrix(
        (SCALE,),
        ("allgather",),
        (65536, 262144, 1048576),
    ),
)
```

注意：

- `total_message_size` 是整个 collective 的消息量；框架只在准备阶段除以 GPU 数一次，生成 `config.json` 的 `coll.byte`。
- `LayerShape` 默认只修改不同规模下的 `group_num/node_num`。需要表达随规模变化的物理链路时，
  可用可选的 `link_bandwidth` 覆盖该层带宽；延迟和未覆盖层仍以 TopoDSL 模板中的
  `LinkSpec` 为统一来源。V100 non-blocking Clos scale 项目用它将每条 leaf-spine 链路设为
  `hosts_per_leaf * host_leaf_bandwidth / spine_count`。
- 项目模块会被自动发现；可用 `run.py projects` 检查是否加载成功。
- 当前搜索策略固定为 `llm_elite + all`，没有跨策略比较。
