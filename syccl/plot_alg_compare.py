#!/usr/bin/env python3
"""
对比 syccl、custom three_step、custom two_step 三种算法的性能曲线。

- syccl: 使用 *_result.json 中的 alg_times（取最小值作为该消息大小的 syccl 时间）
- custom three_step/two_step: 使用对应 *-three_step-resim.json / *-two_step-resim.json 中的 Time 字段

输出:
- 在 ag 目录下生成 plot_alg_compare.png
"""

import json
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt


def extract_size_from_name(name: str) -> int:
    """
    从文件名中提取消息大小（字节），例如:
    1024B-prune=small-result.json -> 1024
    """
    m = re.match(r"(\d+)B-", name)
    if not m:
        raise ValueError(f"无法从文件名中提取消息大小: {name}")
    return int(m.group(1))


def load_json(path: Path):
    with path.open("r") as f:
        return json.load(f)


def main():
    root = Path(__file__).resolve().parent
    ag_dir = root / "build" / "syn_res" / "results-default-nvlink" / "default-nvlink-4hosts-8gpu-8nic-pod" / "ag"
    custom_dir = ag_dir / "custom_algorithms"

    if not ag_dir.exists():
        raise SystemExit(f"ag 目录不存在: {ag_dir}")
    if not custom_dir.exists():
        raise SystemExit(f"custom_algorithms 目录不存在: {custom_dir}")

    # 收集所有 base_name（例如 1024B-prune=small）
    result_files = sorted([p for p in ag_dir.glob("*-result.json") if p.is_file()])
    if not result_files:
        raise SystemExit(f"在 {ag_dir} 下未找到 *-result.json 文件")

    sizes = []
    syccl_times = []
    custom_three_times = []
    custom_two_times = []

    for res_path in result_files:
        base_name = res_path.name.replace("-result.json", "")
        size_bytes = extract_size_from_name(res_path.name)

        # syccl 时间: 使用 alg_times 的最小值
        res_data = load_json(res_path)
        alg_times = res_data.get("alg_times", [])
        if not alg_times:
            print(f"警告: {res_path} 中没有 alg_times 字段，跳过")
            continue
        syccl_time = min(alg_times)

        # custom three_step / two_step resim 的 Time
        three_resim_path = custom_dir / f"{base_name}-three_step-resim.json"
        two_resim_path = custom_dir / f"{base_name}-two_step-resim.json"

        if not three_resim_path.exists() or not two_resim_path.exists():
            print(f"警告: 缺少 custom resim 文件，跳过 {base_name}")
            continue

        three_data = load_json(three_resim_path)
        two_data = load_json(two_resim_path)

        three_time = float(three_data.get("Time"))
        two_time = float(two_data.get("Time"))

        sizes.append(size_bytes)
        syccl_times.append(syccl_time)
        custom_three_times.append(three_time)
        custom_two_times.append(two_time)

    if not sizes:
        raise SystemExit("没有成功收集到任何数据点，检查输入文件是否完整。")

    # 按消息大小排序
    combined = sorted(zip(sizes, syccl_times, custom_three_times, custom_two_times), key=lambda x: x[0])
    sizes, syccl_times, custom_three_times, custom_two_times = map(list, zip(*combined))
    print("sizes(B):",','.join(str(x) for x in sizes))
    print("syccl(us):",','.join(str(x) for x in syccl_times))
    print("custom three_step(us):",','.join(str(x) for x in custom_three_times))
    print("custom two_step(us):",','.join(str(x) for x in custom_two_times))

    # 画图
    plt.figure(figsize=(8, 5))
    plt.loglog(sizes, syccl_times, "o-", label="syccl (min alg_times)")
    plt.loglog(sizes, custom_three_times, "s-", label="custom three_step (resim Time)")
    plt.loglog(sizes, custom_two_times, "^-", label="custom two_step (resim Time)")

    plt.xlabel("Message size (Bytes)")
    plt.ylabel("Time (us)")
    plt.title("syccl vs custom three_step/two_step 性能对比")
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.legend()

    out_path = ag_dir / "plot_alg_compare.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    print(f"已生成对比图: {out_path}")


if __name__ == "__main__":
    main()

