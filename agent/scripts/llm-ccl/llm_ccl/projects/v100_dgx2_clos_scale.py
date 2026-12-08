from pathlib import Path

from llm_ccl.models import ExperimentSpec, LayerShape, ScaleSpec, case_matrix


AGENT_ROOT = Path(__file__).resolve().parents[4]
TEMPLATE_ROOT = (
    AGENT_ROOT
    / "datasets"
    / "syccl"
    / "scheme1_direct_events"
    / "templates"
    / "v100_dgx2_clos"
)


HOST_LEAF_BANDWIDTH_GBPS = 12.5
SPINE_COUNT = 1


def _clos_layers(host_count: int, leaf_count: int) -> tuple[LayerShape, ...]:
    if host_count % leaf_count:
        raise ValueError("host_count must be divisible by leaf_count")
    hosts_per_leaf = host_count // leaf_count
    leaf_spine_bandwidth = hosts_per_leaf * HOST_LEAF_BANDWIDTH_GBPS / SPINE_COUNT
    return (
        LayerShape(1, host_count, 16),
        LayerShape(2, host_count, 1),
        LayerShape(3, leaf_count, hosts_per_leaf),
        LayerShape(4, SPINE_COUNT, leaf_count, f"{leaf_spine_bandwidth:g}GB/s"),
    )

scale_16 = ScaleSpec(
    "16hosts-256gpu",
    256,
    _clos_layers(16, 2),
)
scale_32 = ScaleSpec(
    "32hosts-512gpu",
    512,
    _clos_layers(32, 2),
)
scale_64 = ScaleSpec(
    "64hosts-1024gpu",
    1024,
    _clos_layers(64, 2),
)
scale_128 = ScaleSpec(
    "128hosts-2048gpu",
    2048,
    _clos_layers(128, 4),
)
scale_256 = ScaleSpec(
    "256hosts-4096gpu",
    4096,
    _clos_layers(256, 8),
)
scale_512 = ScaleSpec(
    "512hosts-8192gpu",
    8192,
    _clos_layers(512, 16),
)
scales_1024 = ScaleSpec(
    "1024hosts-16384gpu",
    16384,
    _clos_layers(1024, 32),
)
SIZES = (
    262144,
    16777216,
    1073741824,
)
PROJECT = ExperimentSpec(
    name="v100_dgx2_clos_scale",
    topology_template=TEMPLATE_ROOT / "clos_topo.py",
    instruction_template=TEMPLATE_ROOT / "prompt_template.txt",
    initial_program=TEMPLATE_ROOT / "clos_program.py",
    cases=case_matrix(
        (scale_16, scale_32, scale_64, scale_128, scale_256, scale_512, scales_1024),
        ("allgather",),
        SIZES,
    ),
)
