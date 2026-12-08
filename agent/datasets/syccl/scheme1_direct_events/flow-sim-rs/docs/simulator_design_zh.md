# Rust 流级仿真器设计文档

## 设计目标

本仿真器用于快速评估 SYCCL 展开后的 `candidate-translated.json`，并尽量对齐
SimAI/ns-3 包级仿真的排序结果。它的定位是“SimAI 语义对齐的流级事件仿真器”：

- 保留流级仿真速度，不逐包运行完整 ns-3。
- 输入与 SimAI `sycclFlowModel` 一致，便于同一组 candidate 同时跑 Rust 和 SimAI。
- 不修改 config 中的物理带宽、延迟等参数。
- 通过更贴近 SimAI 执行语义的机制建模提升趋势一致性，而不是靠调参拟合。

## 与传统流级仿真器的区别

传统流级仿真器通常把一次 send 抽象成一个连续流，只按路径瓶颈、理想共享或简单 FIFO
估算完成时间。这种做法速度快，但对 SYCCL/SimAI 的 collective schedule 会丢掉几个关键因素：

- 不区分 `SendComplete` 和 `QpComplete`，容易把发送侧可继续调度时间和接收侧持有 chunk 的时间混在一起。
- 不理解 SYCCL schedule 中的 chunk 持有依赖、source epoch 依赖和 channel 结构。
- 往往只做链路级流量叠加，不建模 RDMA ACK、QP 调度、ACK 优先级和 endpoint 事件延迟。
- 对 multirail 拓扑容易简化成一个全局瓶颈，不能表达每个 GPU 对应 pseudo-NIC 和 rail 的路径差异。
- 对小消息和大量 fanout 的场景，容易低估事件轮次、依赖传播和队列细节对排序的影响。

本仿真器保留“以 flow 为主”的速度优势，但在会影响 SimAI 排序的地方加入事件语义：

- 按 SimAI `SycclFlowModel` 的方式构建 flow dependency graph。
- 把 parent 依赖拆成接收侧完成依赖和发送侧 source-epoch 依赖。
- 每条物理链路维护队列和 busy time，而不是只计算全局瓶颈。
- host/NIC 链路使用 QP round-robin 数据调度，并支持 ACK 优先。
- same-host 大消息使用 packet-head cut-through，避免把尾包完成时间误当成下游链路启动时间。
- cross-host 路径仍按尾包传播，避免网络端过度 cut-through。
- 保留 schedule 中的 epoch 作为发送排序键和 source-epoch 依赖键，但不把 epoch 标签再折算成额外全局延迟。

因此它不是传统意义上的“单流公式估算器”，而是一个按 SimAI schedule 语义驱动的轻量事件仿真器。

## 输入模型

### Config

读取 SYCCL config JSON 中的：

- `coll.name` / `coll.byte`
- `hosts.host_num`
- `hosts.host_gpu_num`
- `hosts.host_nic_num`
- multirail 或 pod/Clos switch layer 的 `switch_num`
- `link_spec` 中的 `memcpy`、host link、NIC link、net link 带宽和延迟

带宽、延迟转换：

```text
bw_bps = bw_mbpus * 8 * 1024 * 1024 * 1_000_000
latency_ns = lat_us * 1000
```

### Translated Schedule

读取：

```text
algorithms[*].final_schedule.Schedule.Events[*].sends[*]
```

每个 send 至少需要：

- `src_gpu`
- `dst_gpu`
- `epoch`
- 所在 event 的 `src_chunk`

`simulate` 默认按输入顺序仿真所有 `algorithms`；指定 `--algorithm-index` 时只仿真对应下标。
`chunk_size_byte` 优先作为 flow size；缺失时使用 config 中的 `coll.byte`。

## 依赖建模

仿真器会先按 `(epoch, 原始顺序)` 对 send 排序，然后构建 flow graph。

每个 `(src_chunk, chunk_index)` 对应一个 channel。每个 send 生成一个 flow，并根据两类规则建立 parent：

- chunk 持有依赖：某 GPU 只有收到 chunk 后才能继续发送该 chunk。
- source epoch 依赖：同一 `(src_chunk, chunk_index, src_gpu)` 的后续 epoch 发送，需要等待上一 epoch 的发送侧完成。

这与 SimAI `SycclFlowModel` 的依赖构建方式一致，但 Rust 仿真器在执行时进一步区分 parent 的释放时间：

- chunk 持有依赖在接收端数据到达后释放，对应接收侧 `QpComplete`。
- source epoch 依赖在首跳发送序列化完成后释放，对应发送侧 `PacketSentFinished`。

## AllGather 对称商

compact sketch 本身描述 GPU 0 的 broadcast tree。传统路径先把它旋转到每个
AllGather root，再为每个 send 创建独立 flow。对称路径在两个相关联的 seam 上寻找可验证的
商：

1. sketch transmission group 轨道；
2. root、GPU 与物理链路轨道。

group 候选键不包含拓扑类型名称。同一 `step/layer` 下，先把 transmission 的 GPU id
映射成各自 layer-group 内的位置；归一化后的 `src/dst` 列表和 group 大小相同后，还要
比较递归 source-release 签名。签名从 root holder 开始，为每个 delivery edge 按父节点
颜色和父 group 内的 destination position 着色，再沿依赖传播。这样 root 已持有数据、
由不同 fanout edge 释放、以及真正同构的 source 不会混为一类。若代表 schedule 不能通过
chunk 持有依赖检查，则该 case 自动保留全部 transmission。

root copy 在如下群作用下构成等价轨道：

```text
(host, local_gpu) ->
((host + root_host) mod host_count,
 (local_gpu + root_local) mod gpus_per_host)
```

`simulate-sketch` 求上述 schedule 旋转与物理拓扑自同构的交集，再直接仿真商系统：

- 只有发送特征和 source-release 都同构的 transmission 才共享代表 flow；其余
  transmission 在 root quotient 内保留。
- 对每个候选 host/local 生成元，仿真器验证它是否保持所有物理有向链路及其带宽、延迟、
  path kind。只验证生成元本身；自同构的复合天然仍是自同构，无需枚举闭包
  后重复扫描链路。
- 非恒等置换允许固定共享 NIC、leaf、spine 或 uplink。root stabilizer 作为 multiplicity
  进入代表 slice 的有效负载；经因果验证的 group multiplicity 单独进入代表 flow。
- 完成时间仍由事件依赖图的最晚完成事件决定；并行的对称 group 不按 group 数量重复相加。

这套 fast path 的资格不依赖 `Multirail` 或 `Clos` 名称：类型只参与构造真实节点映射和
路由，不参与“是否允许对称复用”的策略判断。uniform multirail、共享 NIC 和 Clos 都走
相同的生成元验证与 transmission 签名路径。若只有恒等自同构，所有 root 都成为代表。
AllToAll 目前仍走完整展开路径。

需要特别注意，group 和 root/link 不是两个可以无条件独立相乘的群作用。root/link 商会把
原来位于不同物理链路的 parent edge 映射到同一个代表队列；这些 edge 可能因此具有不同的
release 时刻。若只比较 compact parent node 并把 group 数量作为每一跳的统一标量，会同时
丢失依赖次序和 per-hop stabilizer。当前实现遇到这种情况会保留 group，只应用仍然精确的
root/link quotient。

完整展开实现会用 root-major 的事件插入顺序打破同一时间戳、同 epoch、同剩余路径的优先级
平局；这个顺序依赖 GPU 标签，并不在拓扑自同构下保持不变。商仿真使用代表轨道的规范顺序，
因此一般 case 与完整展开一致，但大量完全同时到达的 flow 仍可能出现微小标签顺序差异。
被折叠负载以可流水化 slice batch 进入同一优先队列，资源 busy time 使用完整 multiplicity，
profile serialize time 则保留单条原始 flow 的开销。

profile 的稳定索引面仍是原始 compact sketch。仿真器从 GPU 0 的代表 translation
汇总 timing，并使用原始 `transmission_index`、`step`、`layer`、`group`、`srcs` 和
`dsts` 生成每条 sketch transmission 的既有输出字段。资源统计保留整批 busy time；复制
到原始 transmission 的 serialize time 使用单条 flow 的字节数，避免把 batch 总量重复
记到每条 profile。

## 拓扑与路由

当前支持 multirail 和两层 pod/Clos。same-host 路径为：

```text
same-host:
src_gpu -> host_nvswitch -> dst_gpu

multirail cross-host:
src_gpu -> src_pseudo_nic -> rail_switch -> dst_pseudo_nic -> dst_gpu

Clos cross-host:
src_gpu -> src_nic -> src_leaf [-> spine -> dst_leaf] -> dst_nic -> dst_gpu
```

一个 NIC 可以映射一个或多个 local GPU。multirail 要求 `switch_num == host_nic_num`；
Clos 的 host 数需能按 leaf 数均匀分组。

## 链路队列与事件语义

每条链路维护：

- `busy_until_ns`
- data queue
- ACK queue
- transmissions
- busy time
- queue wait time

数据包大小使用 flow size 加 RDMA data header；ACK 使用固定 wire size。ACK 在链路队列中优先于普通数据，用于近似 RDMA completion 对后续依赖的影响。

same-host 大消息在 host 链路上可以按 packet head 释放下游 hop，使下游链路尽早开始，而不是等待整个 flow 尾包。

## 机制性修正项

所有修正项都来自 schedule 结构和 config，不改物理参数。

### Origin Slice 与链路优先级

跨 host flow 按 512 KiB 切片：

```text
slice_count = max(1, ceil(flow_size / 512 KiB))
```

每个 slice 独立携带 RDMA data header，并依次按以下键进入链路优先队列：

```text
epoch 升序
remaining collective path 降序
arrival time 升序
slice index 升序
```

`remaining collective path` 同时包含当前 flow 的剩余 hop 和依赖后继的最长路径。ACK 使用独立
队列并优先于数据。源端 fanout 压力由这些显式 slice 队列体现，不再添加全局 fanout 修正项。

### Epoch Barrier

定义：

```text
epoch_barrier_ns = 0
```

SYCCL final schedule 中的 `epoch` 字段在 perf model 里用于发送优先级和队列排序，不是需要额外乘
网络往返延迟的仿真轮次数。依赖传播已经由 flow graph 的 recv/source parent 和链路事件处理，
因此不再根据 `max_epoch` 叠加全局 barrier；`max_epoch` 仍保留在输出中作为诊断信息。

## 输出指标

单 case 输出包含：

- `time_us`：最终仿真完成时间。
- `finish_time_ns`：最终完成时间，单位 ns。
- `flow_count`：flow 数量。
- `channel_count`：channel 数量。
- `total_queue_wait_ns`：所有链路排队等待总和。
- `max_epoch`：最大 epoch 编号。
- `epoch_barrier_ns`：保留字段；当前为 0，不再由 raw epoch 标签推导额外延迟。
- `links`：每条活跃链路的 transmissions、busy time、queue wait 和最后完成时间。

## 对齐判定

对已有 SimAI baseline 的 case，compare 报告使用：

```text
absolute_ratio = max(rust_time, simai_time) / min(rust_time, simai_time)
```

默认要求：

- 有效 case 中至少 95% 满足 `absolute_ratio <= 5`。
- 去重 schedule 后做 pairwise 趋势比较；SimAI 两方案时间差不超过较小值 5% 的 pair 不参与判断。
- 剩余 pair 的趋势一致率至少 95%。

## 当前限制

- `simulate-sketch` 的 group/root fast path 当前只用于 AllGather；AllToAll 使用完整展开。
- 路由模型当前支持 multirail 和两层 pod/Clos，不支持任意层数或非均匀链路参数的 Clos。
- 不模拟完整 ns-3 packet stack、拥塞控制、随机丢包或交换机内部 buffer。
- 当前模型针对 SYCCL translated schedule 和 SimAI `sycclFlowModel` 语义设计，不保证直接适用于其他 collective runtime。
