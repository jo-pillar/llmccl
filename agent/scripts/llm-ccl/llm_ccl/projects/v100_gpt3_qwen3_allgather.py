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


TP_32 = ScaleSpec(
    "2hosts-32gpu",
    32,
    (
        LayerShape(1, 2, 16),
        LayerShape(2, 2, 1),
        LayerShape(3, 2, 1),
        LayerShape(4, 1, 2),
    ),
)
TP_64 = ScaleSpec(
    "4hosts-64gpu",
    64,
    (
        LayerShape(1, 4, 16),
        LayerShape(2, 4, 1),
        LayerShape(3, 2, 2),
        LayerShape(4, 1, 2),
    ),
)

# Union of GPT-3 6.7B and Qwen3-8B AllGather sizes for TP=32.
TP_32_SIZES = (
    128,
    512,
    16777216,
    33554432,
    67108864,
    206045184,
    1244659712,
)

# All cases are prepared from the current topology template for new searches.
TP_64_SIZES = (
    256,
    512,
    16777216,
    33554432,
    67108864,
    206045184,
    1244659712,
)


PROJECT = ExperimentSpec(
    name="v100_gpt3_qwen3_allgather",
    topology_template=TEMPLATE_ROOT / "clos_topo.py",
    instruction_template=TEMPLATE_ROOT / "prompt_template.txt",
    initial_program=TEMPLATE_ROOT / "clos_program.py",
    cases=(
        *case_matrix((TP_32,), ("allgather",), TP_32_SIZES),
        *case_matrix((TP_64,), ("allgather",), TP_64_SIZES),
    ),
)
