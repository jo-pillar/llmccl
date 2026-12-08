# SyCCL: Exploiting Symmetry for Efficient Collective Communication Scheduling

SyCCL is a scalable collective schedule synthesizer that aims to quickly synthesize near-optimal schedules for production-scale machine-learning jobs. It leverages collective and topology symmetries to decompose the original collective communication demand into smaller sub-demands within smaller topology subsets. Specifically, SyCCL proposes efficient search strategies to quickly explore potential sub-demands, synthesizes corresponding sub-schedules, and integrates these sub-schedules into complete schedules. For more details, please refer to our paper in [SIGCOMM 2025](https://dl.acm.org/doi/10.1145/3718958.3750499).

SyCCL formulates the schedule problems of sub-demands as Mixed Integer Linear Programming (MILP) problems for *AllGather/ReduceScatter* and Linear Programming (LP) problems for *AllToAll*. While an internal solver was used for the SyCCL paper, for the convenience of other researchers, we adopt the non-commercial solver SCIP in this repository.

Note that the efficiency of solving linear programming problems may be limited by SCIP, so using faster solvers (e.g. Gurobi) is recommended for your own research if available. You can refer to [this implementation](https://github.com/cubele/syccl-grb) as an example.

## Building Synthesizer

1. Install prerequisites
```bash
apt-get install wget cmake g++ m4 xz-utils libgmp-dev unzip zlib1g-dev libboost-program-options-dev libboost-serialization-dev libboost-regex-dev libboost-iostreams-dev libtbb-dev libreadline-dev pkg-config git liblapack-dev libgsl-dev flex bison libcliquer-dev gfortran file dpkg-dev libopenblas-dev rpm
```

2. Download the [SCIP](https://www.scipopt.org) optimization suite scipoptsuite-x.y.z.tar and install it

```bash
tar xvf scipoptsuite-x.y.z.tar
cd scipoptsuite-x.y.z
mkdir build
cd build
cmake .. -DAUTOBUILD=on -DTPI=tny
make -j
make check
make install
```

The default installation path is ```/usr/local```. You can modify the path by changing the command:

```bash
cmake .. -DAUTOBUILD=on -DTPI=tny -DCMAKE_INSTALL_PREFIX=/path/to/SCIP
```

3. Install SCIPpp interface for C++
```bash
git clone https://github.com/scipopt/SCIPpp.git
cd SCIPpp
cmake . -DCMAKE_PREFIX_PATH=/path/to/SCIP # change the path of SCIP, e.g., /usr/local
make ScipPP
make install
```
The default installation path is also ```/usr/local```.

4. Build syntheiszer
``` bash
git clone https://github.com/aliyun/symccl.git
cd symccl
mkdir build
cd build
cmake .. -DSCIP_SUITE_DIR=/path/to/SCIP -DSCIP_PP_DIR=/path/to/SCIPpp
make -j
```

If it succeeds, a binary ```synthesize``` will be generated in the directory ```build```.

## Running Synthesizer

SyCCL uses configuration file in json format as the input. We provide several configuration files in directory ```config``` as examples, and you can modify these files to adapt to your topology. In addition, we provide a script ```gen_single_config.py``` in ```scripts``` as an example to generate new configuration files. In the ```build``` directory, run the following command, which use ```default.json``` by default:

``` bash
./synthesize solve
```

To specify the configuration file, add the ```-f``` parameter:
``` bash
./synthesize -f ../config/a100-8gpu-4nic-clos-ag.json solve
```

The result will be stored in a json file indicated by the ```solve_output``` field in the configuration file. 

To run the test cases in our paper, we provide a script ```runexp.sh``` in ```scripts``` to generate the configuration files and execute the synthesizer with the generated files.

## 工具脚本说明

### 概述

SyCCL 提供了几个实用脚本来简化配置生成、批量实验、自定义算法开发和性能评估。这些脚本协同工作，提供从配置到评估的完整工作流程。

### 1. config_gen.py - 配置文件生成器

**功能：** 为不同硬件拓扑和集合通信操作生成配置文件。

**主要特性：**
- 支持多种硬件平台（A100、H800、NVLink 等）
- 可配置拓扑参数（主机数、GPU 数、NIC 数、交换机数）
- 链路规格配置（带宽、延迟）
- 求解器和剪枝策略配置

**作为模块使用：**
```python
from scripts.config_gen import ConfigGen

# 创建配置生成器
cfg = ConfigGen()

# 设置求解器参数
cfg.set_solve_br(0.2)  # balance ratio

# 生成 A100 配置
config = cfg.a100conf(
    chunk_size_B=1048576,  # 每个 chunk 1MB
    nhosts=4,              # 主机数
    ngpus=8,               # 每主机 GPU 数
    nnics=4,               # 每主机 NIC 数
    nleaf=2,               # leaf 交换机数
    nspine=1,              # spine 交换机数
    prune_type="small",
    solve_output="./output/result.json",
    sketch_output="./output/sketch.json",
    a2a=False              # False 表示 AllGather，True 表示 AllToAll
)

# 保存配置
import json
with open("config.json", "w") as f:
    json.dump(config, indent=2)
```

**支持的拓扑：**
- `a100conf()`: A100 + Clos 拓扑
- `h800conf()`: H800 + 多轨拓扑  
- `default_nvlink_conf()`: 基于 NVLink 的 pod 拓扑

### 2. runexp.py - 批量实验运行器

**功能：** 自动化运行不同 chunk 大小和配置的批量实验。

**用法：**
```bash
python scripts/runexp.py <实验名称> <输出目录> <balance_ratio>
```

**参数说明：**
- `实验名称`: 预定义的实验类型
  - `a100`: A100，4 主机，8 GPU，4 NIC
  - `a100-2`: A100，2 主机  
  - `h800`: H800，8 主机
  - `h800-32`: H800，32 主机
  - `h800-64`: H800，64 主机
  - `custom-nvlink`: 自定义 NVLink 拓扑（2 主机）
  - `custom-nvlink-32`: 自定义 NVLink 拓扑（4 主机）
- `输出目录`: 保存结果和日志的目录
- `balance_ratio`: 求解器平衡比例（例如 0.2、1.0）

**示例：**
```bash
# 运行自定义 NVLink 实验，balance ratio 设为 0.2
python scripts/runexp.py custom-nvlink ./results 0.2

# 运行 H800 实验  
python scripts/runexp.py h800 ./results 0.5
```

**脚本功能：**
1. 为多个 chunk 大小（1KB 到 4GB）生成配置文件
2. 自动创建输出目录
3. 对每个配置调用 synthesize 求解器
4. 用结构化命名保存结果和日志

**输出目录结构：**
```
输出目录/
├── ag/                              # AllGather 实验
│   ├── configs/
│   │   ├── 1024B-prune=small-config.json
│   │   ├── 4096B-prune=small-config.json
│   │   └── ...
│   ├── 1024B-prune=small-result.json
│   ├── 1024B-prune=small-log.txt
│   └── ...
└── a2a/                             # AllToAll 实验
    └── ...
```

### 3. custom_allgather.py - 自定义算法生成器

**功能：** 批量生成自定义 AllGather 通信调度算法（类似 runexp.py 的批量生成功能）。

**支持的算法：**
- **two_step**: 两步算法（源 GPU → 其他组的同号 GPU → 本地广播）
- **three_step**: 三步算法（源 GPU → Stop 邻居 + Forward 邻居 → Bridge 目标 → 本地广播）
- **two_step_4n32**: 两步算法（32 GPU / 8 组）
- **three_step_4n32**: 三步算法（32 GPU / 8 组）

**命令行用法：**

**1. 批量生成模式（推荐）：**
```bash
# 为配置目录中的所有配置生成算法
python custom_allgather.py batch \
    --configs-dir ./results/experiment/ag/configs \
    --output-dir ./results/experiment/ag/custom_algos

# 只生成特定算法类型
python custom_allgather.py batch \
    --configs-dir ./configs \
    --output-dir ./output \
    --algorithms two_step

# 只处理特定消息大小
python custom_allgather.py batch \
    --configs-dir ./configs \
    --output-dir ./output \
    --message-sizes 1024 4096 16384

# 自定义模板
python custom_allgather.py batch \
    --configs-dir ./configs \
    --output-dir ./output \
    --template ./my_template.json
```

**2. 单个文件生成模式：**
```bash
# 使用配置文件生成（自动读取参数）
python custom_allgather.py single two_step output.json --config ./config.json

# 不使用配置文件（仅生成调度数据）
python custom_allgather.py single three_step output.json
```

**输出：**
批量模式会为每个配置文件生成对应的算法文件：
```
output_dir/
├── 1024B-prune=small-two_step.json
├── 1024B-prune=small-three_step.json
├── 4096B-prune=small-two_step.json
├── 4096B-prune=small-three_step.json
└── ...
```

### 4. run_custom_resim.py - 性能评估对比工具

**功能：** 运行 resim 评估，对比 SyCCL 求解器和自定义算法的性能。

**特性：**
- 自动运行 resim 对 SyCCL 结果和自定义算法进行评估
- 提取并对比执行时间
- 生成性能对比报告和汇总表格
- 支持单个配置或批量评估

**命令行用法：**

**1. 批量评估模式（推荐）：**
```bash
# 基本用法：评估整个实验目录
python run_custom_resim.py batch --base-dir ./results/experiment/ag

# 指定自定义算法目录（默认: $base_dir/custom_algos）
python run_custom_resim.py batch \
    --base-dir ./results \
    --custom-dir ./my_custom_algos

# 指定输出目录（默认: $base_dir/resim_results）
python run_custom_resim.py batch \
    --base-dir ./results \
    --output-dir ./evaluation_results

# 只评估特定消息大小
python run_custom_resim.py batch \
    --base-dir ./results \
    --message-sizes 1024 4096 16384

# 跳过 SyCCL 结果的 resim（只评估自定义算法）
python run_custom_resim.py batch \
    --base-dir ./results \
    --skip-syccl
```

**2. 单个配置评估模式：**
```bash
python run_custom_resim.py single \
    --config ./config.json \
    --syccl-result ./result.json \
    --custom-algos ./custom/algo1.json ./custom/algo2.json \
    --output-dir ./eval_output
```

**目录结构要求：**
批量模式需要以下目录结构：
```
base_dir/
├── configs/                      # 配置文件目录
│   ├── 1024B-prune=small-config.json
│   └── ...
├── 1024B-prune=small-result.json # SyCCL 结果文件
├── custom_algos/                 # 自定义算法目录（可通过 --custom-dir 指定）
│   ├── 1024B-prune=small-two_step.json
│   ├── 1024B-prune=small-three_step.json
│   └── ...
└── resim_results/                # 输出目录（自动创建）
    ├── 1024B-prune=small/
    │   ├── syccl-resim.json
    │   ├── two_step-resim.json
    │   └── three_step-resim.json
    └── summary.json              # 汇总报告
```

**输出示例：**
```
================================================================================
性能对比结果:
================================================================================
SyCCL 求解器:  50.645000 μs
two_step       : 59.132000 μs (↑ 16.76%)
three_step     : 68.049000 μs (↑ 34.36%)
================================================================================

配置                          | 消息大小    | SyCCL (μs) | two_step (μs) | three_step (μs)
----------------------------------------------------------------------------------------------------
1024B                          |        1024 | 50.65      | 59.13         | 68.05
4096B                          |        4096 | 78.32      | 85.47         | 95.21
```

**输出目录结构：**
```
$base_dir/custom/
├── 1024B-prune=small-three_step-algorithm.json
├── 1024B-prune=small-three_step-resim.json
├── 1024B-prune=small-two_step-algorithm.json
├── 1024B-prune=small-two_step-resim.json
├── 4096B-prune=small-three_step-algorithm.json
└── ...
```

```

## 完整工作流示例

结合所有脚本的典型工作流程：

```bash
# 步骤 1: 运行基准实验获得最优调度
python scripts/runexp.py custom-nvlink ./build/results 0.2

# 步骤 2: 批量生成自定义算法
python custom_allgather.py batch \
    --configs-dir ./build/results/custom-nvlink-2hosts-8gpu-8nic-pod/ag/configs \
    --output-dir ./build/results/custom-nvlink-2hosts-8gpu-8nic-pod/ag/custom_algos \
    --algorithms two_step three_step

# 步骤 3: 批量评估并对比性能
python run_custom_resim.py batch \
    --base-dir ./build/results/custom-nvlink-2hosts-8gpu-8nic-pod/ag

# 步骤 4: 查看汇总结果
cat ./build/results/custom-nvlink-2hosts-8gpu-8nic-pod/ag/resim_results/summary.json | jq '.'
```

**分步骤说明：**

1. **runexp.py**: 使用 SyCCL 求解器生成最优调度，保存在 `*-result.json`
2. **custom_allgather.py**: 批量生成自定义算法（two_step, three_step）
3. **run_custom_resim.py**: 对所有算法（SyCCL + 自定义）运行 resim 评估
4. 查看 `summary.json` 或终端输出的对比表格

**快速评估单个配置：**
```bash
# 生成单个自定义算法
python custom_allgather.py single two_step my_algo.json \
    --config ./configs/1048576B-prune=small-config.json

# 针对特定配置评估
python run_custom_resim.py single \
    --config ./configs/1048576B-prune=small-config.json \
    --syccl-result ./1048576B-prune=small-result.json \
    --custom-algos my_algo.json
```

## Real-world Evaluation

To evaluate the performance of SyCCL in real world, we exploit [MSCCL](https://github.com/Azure/msccl) as the runtime, which uses an xml file to describe the scheduling strategy.
To transfer the result file to MSCCL xml file, we provide a script ```transfer_to_msccl.py``` in ```scripts```:

```bash
git clone https://github.com/microsoft/msccl-tools.git
cd msccl-tools
pip install -r requirements.txt
pip install .
python3 transfer_to_msccl.py <result json file> | <result json directory>
```

Then, follow the guidance of [MSCCL](https://github.com/Azure/msccl) to execute the perftest or end-to-end training. Note that for Megatron, the communication of data parallelism (DP) is in-place and that of tensor parallelism (TP) is out-of-place. Thus, ```transfer_to_msccl.py``` generates two types of xml files indicated by ```inplace=True``` and ```inplace=False``` respectively.

## Extending Synthesizer

### Customizing sketches

SyCCL exploits sketches to reduce the the searching space and break down the collective communication into multiple sub-demands. To explore more potential sketches, SyCCL provides an interface to support customized sketches in ```src/Sketch/SeachECSet.cpp```. You can define your sketches in the function ```Algorithm::CustomizeSketch()``` and set ```"customize_sketch": true``` in the configuration file. As the sketches searched by SyCCL do not depend on the type of collective communication, you can set ```"save_sketch": true``` to save the sketches in the file indicated by ```sketch_path``` and set ```"use_sketch_input": true``` to re-use the saved sketches.

### Exploring alternative solvers

Additionally, SyCCL provides the interface for user to explore alternative solving methods(e.g. Greedy/Heuristic based) other than MILP/LP based methods for better scalability. Refer to the base class in ```include/Solver/AlgoSolver.h``` for more details.

### Migrating to other topologies

Although the modeling works for any input topology, the code currently only works with with certain switched topologies. For direct connect topologies or more complex switched topologies, you may need to modify the code accordingly. 

Comments inside this codebase describes how the code makes assumptions about the topology and how to modify it for other topologies.

## License
SyCCL is an open source project developed by Alibaba Cloud and licensed under the Apache License (Version 2.0)
This product contains various third-party components under other open source licenses. 
See the NOTICE file for more information.