from __future__ import annotations

import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOPOLOGY_DIR = ROOT / "agent" / "examples" / "topologies"
CLOS_TOPO = TOPOLOGY_DIR / "clos_topo.py"
MULTIRAIL_TOPO = TOPOLOGY_DIR / "multirail_topo.py"
TORUS_TOPO = TOPOLOGY_DIR / "torus_topo.py"


def test_clos_topo_example_builds_expected_connections():
    namespace = runpy.run_path(str(CLOS_TOPO))

    topology = namespace["topology"]
    connections = topology.connections

    assert len(connections) == 298
    assert _count_edges(connections, "gpu[", "gpu[") == 224
    assert _count_edges(connections, "gpu[", "host[") == 64
    assert _count_edges(connections, "host[", "leaf[") == 8
    assert _count_edges(connections, "leaf[", "spine[") == 2


def test_multirail_topo_matches_syccl_4host_8rail_config():
    namespace = runpy.run_path(str(MULTIRAIL_TOPO))

    topology = namespace["topology"]
    connections = topology.connections

    assert len(connections) == 128
    assert _count_edges(connections, "gpu[", "gpu[") == 64
    assert _count_edges(connections, "gpu[", "nic[") == 32
    assert _count_edges(connections, "nic[", "rail[") == 32

def test_torus_topo_uses_400gbps_100ns_links():
    namespace = runpy.run_path(str(TORUS_TOPO))

    topology = namespace["topology"]
    connections = topology.connections

    assert len(connections) == 32
    assert _count_edges(connections, "gpu[", "gpu[") == 32
    assert {link.bandwidth for link in connections.values()} == {"400Gb/s"}
    assert {link.latency for link in connections.values()} == {"100ns"}


def _count_edges(connections, left_prefix: str, right_prefix: str) -> int:
    total = 0
    for src, dst in connections:
        endpoints = (src.node_id, dst.node_id)
        if endpoints[0].startswith(left_prefix) and endpoints[1].startswith(right_prefix):
            total += 1
        elif endpoints[0].startswith(right_prefix) and endpoints[1].startswith(left_prefix):
            total += 1
    return total
