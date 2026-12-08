import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simpletes.node import Node, NodeDatabase, Status
from simpletes.policies.base import PendingFinalize
from simpletes.policies.llm_elite import LLMElitePolicy


def _done_node(
    node_id: str,
    score: float,
    code: str,
    reflection: str | None = None,
    bottleneck_profile: dict | None = None,
) -> Node:
    metrics = {"combined_score": score, "validity": 1.0}
    if bottleneck_profile is not None:
        metrics["bottleneck_profile"] = bottleneck_profile
    return Node(
        id=node_id,
        code=code,
        metrics=metrics,
        score=score,
        status=Status.DONE,
        reflection=reflection,
    )


def test_all_strategy_uses_only_best_elite_as_full_code_inspiration():
    policy = LLMElitePolicy(
        num_chains=1,
        elite_selection_strategy="all",
        llm_policy_pool_size=10,
    )
    weak = _done_node("weak", 1.0, "WEAK_CODE")
    best = _done_node("best", 3.0, "BEST_CODE")
    policy.elite_sets[0] = [weak, best]

    selected = policy._select_from_chain(0, [weak, best], n=5)

    assert [node.id for node in selected] == ["best"]


def test_all_strategy_policy_context_keeps_only_best_bottleneck_and_other_reflections():
    policy = LLMElitePolicy(
        num_chains=1,
        elite_selection_strategy="all",
        llm_policy_pool_size=10,
    )
    best = _done_node(
        "best",
        3.0,
        "BEST_CODE_SHOULD_BE_SENT_AS_INSPIRATION_NOT_POLICY_CONTEXT",
        reflection="best reflection",
        bottleneck_profile={"marker": "best-profile", "critical_flow_chain": {"latest_flow_id": 7}},
    )
    other = _done_node(
        "other",
        2.0,
        "OTHER_CODE_SHOULD_NOT_APPEAR",
        reflection="alternate relay layout with lower contention",
        bottleneck_profile={"marker": "other-profile"},
    )
    policy.elite_sets[0] = [other, best]

    context = policy.get_policy_context(0, NodeDatabase())

    assert "[ELITE POOL LEDGER]" in context
    assert "[BEST ELITE BOTTLENECK PROFILE]" in context
    assert "best-profile" in context
    assert "alternate relay layout with lower contention" in context
    assert "OTHER_CODE_SHOULD_NOT_APPEAR" not in context
    assert "BEST_CODE_SHOULD_BE_SENT_AS_INSPIRATION_NOT_POLICY_CONTEXT" not in context
    assert "other-profile" not in context


def test_all_strategy_can_hide_best_bottleneck_profile():
    policy = LLMElitePolicy(
        num_chains=1,
        elite_selection_strategy="all",
        llm_policy_pool_size=10,
        include_profile_data=False,
    )
    best = _done_node(
        "best",
        3.0,
        "BEST_CODE",
        reflection="best reflection",
        bottleneck_profile={"marker": "best-profile"},
    )
    policy.elite_sets[0] = [best]

    context = policy.get_policy_context(0, NodeDatabase())

    assert "best-profile" not in context
    assert "BEST ELITE BOTTLENECK PROFILE" not in context


def test_no_profile_reflection_does_not_reuse_profile_bearing_generation_prompt():
    policy = LLMElitePolicy(
        num_chains=1,
        include_profile_data=False,
        llm_policy_model="test-model",
        task_instruction=(
            "Task without diagnostics.\n"
            "- `bottleneck_profile`: should be removed\n"
            "## Bottleneck Profile\nSECRET_STATIC_PROFILE_DOC\n"
        ),
    )
    node = _done_node(
        "winner",
        3.0,
        "WINNER_CODE",
        bottleneck_profile={"marker": "SECRET_METRIC_PROFILE"},
    )
    node.llm_input = "SECRET_HISTORICAL_PROFILE_CONTEXT"
    captured = {}

    async def fake_generate(**kwargs):
        captured.update(kwargs)
        return "Approach: used a compact tree.\n\nInsight: compare the scalar score."

    policy._llm_generate = fake_generate
    reflection = asyncio.run(policy.reflect_on_winner(node))

    prompt = captured["messages"][0]["content"]
    assert reflection.startswith("Approach:")
    assert "SECRET_HISTORICAL_PROFILE_CONTEXT" not in prompt
    assert "SECRET_STATIC_PROFILE_DOC" not in prompt
    assert "SECRET_METRIC_PROFILE" not in prompt
    assert "bottleneck_profile" not in prompt
    assert "combined_score" in prompt


def test_auto_accept_appends_batch_winner_without_llm_curation():
    policy = LLMElitePolicy(
        num_chains=1,
        elite_selection_strategy="all",
        llm_policy_pool_size=1,
        llm_elite_auto_accept=True,
    )
    existing = _done_node("existing", 1.0, "EXISTING_CODE")
    winner = _done_node("winner", 2.0, "WINNER_CODE")
    policy.elite_sets[0] = [existing]
    pending = PendingFinalize(
        gen_id=7,
        chain_idx=0,
        children=[("winner", None)],
        inspirations=["existing"],
    )

    result = asyncio.run(policy._finalize_hook_unlocked(pending, winner))
    policy._finalize_hook_locked(pending, winner, result)

    assert result["action"] == "add"
    assert result["used_llm"] is False
    assert [node.id for node in policy.elite_sets[0]] == ["existing", "winner"]
    assert policy.elite_history[-1]["action"] == "add"
