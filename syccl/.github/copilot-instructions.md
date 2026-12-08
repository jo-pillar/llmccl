# SyCCL Development Guide

SyCCL is a scalable collective communication schedule synthesizer for production ML jobs, leveraging symmetry to decompose communication demands into smaller sub-problems solved via MILP/LP.

## Build Commands

### Building the Synthesizer

```bash
# After installing SCIP and SCIPpp (see README.md for details)
mkdir build && cd build
cmake .. 
make -j
```

This produces the `synthesize` binary in the `build/` directory.

## Running the Synthesizer
if you don‘t  know how to run something  you can refer to README 

## Architecture Overview

### Core Components

**Sketch Module** (`src/Sketch/`, `include/Sketch/`)
- Decomposes collective communication into sub-demands using symmetry
- `Algorithm.cpp`: Main scheduling algorithm and sketch exploration
- `SearchECSet.cpp`: Contains `Algorithm::CustomizeSketch()` for custom sketch definitions
- `Collective.cpp`: Represents collective operations (AllGather, ReduceScatter, AllToAll)
- `CommGraph.cpp`: Communication graph construction and manipulation
- `Topology.cpp`: Hardware topology representation

**Solver Module** (`src/Solver/`, `include/Solver/`)
- Formulates and solves MILP (AllGather/ReduceScatter) and LP (AllToAll) problems
- `AlgoSolver.h`: Base class interface for alternative solver implementations
- `MIPSolver.cpp`: SCIP-based MILP/LP solver (default implementation)
- `ProcessTopology.cpp`: Topology preprocessing for solver

**PerfModel Module** (`include/PerfModel/`)
- Performance modeling and simulation
- Validates schedules and estimates execution time

### Key Data Flow

1. **Input**: JSON config file specifies topology, collective operation, solver parameters, pruning rules
2. **Sketch Exploration**: Symmetry-based decomposition into sub-demands
3. **Solving**: MILP/LP formulation and solving for each sub-demand
4. **Integration**: Sub-schedules combined into complete schedule
5. **Output**: JSON result file with detailed scheduling events

### Configuration Structure

Config files (`config/*.json`) contain:
- `coll`: Collective operation (allgather/alltoall/reducescatter), message size
- `hosts`: Number of hosts, GPUs per host, NICs per host, interconnect type
- `topo`: Layer topology (local, host, nic, switch layers)
- `sketch`: Custom sketch options (`customize_sketch`, `use_sketch_input`, `save_sketch`)
- `algo_solve`: Algorithm selection parameters, time thresholds, output path


### Extending the Synthesizer

**Custom Sketches**: Modify `Algorithm::CustomizeSketch()` in `src/Sketch/SearchECSet.cpp`. Set `"customize_sketch": true` in config. Save/reuse sketches via `sketch_path`.

**Alternative Solvers**: Implement `Solver::AlgoSolverBase` interface in `include/Solver/AlgoSolver.h` for greedy/heuristic methods.

**Topology Support**: Currently optimized for switched topologies. Direct-connect or complex topologies may require code modifications (see inline comments).

## Key Conventions

### Terminology
- **Chunk**: Unit of data transferred in collective operation
- **Sketch**: Decomposition pattern defining how communication is broken into sub-demands
- **Sub-demand**: Smaller collective operation within topology subset
- **Layer**: Topology hierarchy level (local GPU memory → host links → NIC → switches)
- **Balance Ratio**: Controls load balancing vs optimality tradeoff

### File Naming Patterns
- Config files: `{platform}-{gpus}-{nics}-{topo}-{op}.json` (e.g., `a100-8gpu-4nic-clos-ag.json`)
- Result files from runexp: `{size}B-prune={type}-result.json` (e.g., `1048576B-prune=small-result.json`)
- Custom algorithm outputs: `{size}B-prune={type}-{algorithm}.json` (e.g., `1024B-prune=small-two_step.json`)



## Debugging

SyCCL provides a comprehensive logging system and supports GDB debugging for solving complex problems.

### Logging System

The logging system is defined in `include/common/log.h` with three subsystems and four levels:

**Log Subsystems:**
- `ALGO`: Sketch exploration and algorithm generation
- `SOLVER`: MILP/LP formulation and solving
- `PERFMODEL`: Topology construction and performance simulation

**Log Levels (increasing verbosity):**
- `LOG_LEVEL_NONE` (0): No output
- `LOG_LEVEL_INFO` (1): High-level progress and results
- `LOG_LEVEL_TRACE` (2): Detailed execution flow
- `LOG_LEVEL_DEBUG` (3): Fine-grained debugging information

**Usage in code:**
```cpp
LOOOG(ALGO, INFO, "Collective: %s", coll->toStr().c_str());
LOOOG(SOLVER, TRACE, "Solving MILP for demand %d", demand_id);
LOOOG(PERFMODEL, DEBUG, "Link bandwidth: %.2f MB/us", bw);

// Simple output without timestamp/file/line
LOG(ALGO, INFO, "Result: %s", result.c_str());
```

### Controlling Log Output


**Adjust Subsystem Log Levels:**
Edit lines 19-21 in `include/common/log.h`:
```cpp
#define LOG_LEVEL_ALGO LOG_LEVEL_INFO        // Change to TRACE or DEBUG
#define LOG_LEVEL_PERFMODEL LOG_LEVEL_TRACE  // Enable detailed perfmodel logs
#define LOG_LEVEL_SOLVER LOG_LEVEL_DEBUG     // Enable fine-grained solver logs
```

After changing log levels, rebuild:
```bash
cd build && make -j
```

**Log Output Format:**
```
[2026-02-03 17:30:45.123][Algorithm.cpp:70][ALGO][INFO] Collective: AllGather(32768B)
[2026-02-03 17:30:45.456][MIPSolver.cpp:145][SOLVER][TRACE] Solving sub-demand 0
```

### Debugging with GDB

For complex issues, combine logging with GDB :

**1. Build with Debug Symbols:**
```bash
cd build
cmake .. -DCMAKE_BUILD_TYPE=Debug 
make -j
```

### Combined Debugging Strategy

For complex problems, use this iterative approach:

1. **Start with INFO logs** to understand high-level flow
2. **Enable TRACE logs** for the relevant subsystem (ALGO/SOLVER/PERFMODEL)
3. **Identify suspicious function** from log timestamps or output
4. **Set GDB breakpoint** at that function
5. **Inspect variables** at breakpoint to verify assumptions
6. **Enable DEBUG logs** if needed for more detail
7. **Use conditional breakpoints** to catch specific scenarios


### Helper Functions for Logging

The logging system provides utility functions for common data structures:
```cpp
#include "common/log.h"

// Convert collections to strings for logging
std::string mapToStr(const std::map<int, int> &m);
std::string setToStr(const std::set<int> &s);
std::string vecToStr(const std::vector<int> &v);

// Usage:
LOOOG(ALGO, DEBUG, "GPU mapping: %s", mapToStr(gpu_map).c_str());
LOOOG(SOLVER, TRACE, "Source GPUs: %s", vecToStr(srcs).c_str());
```
