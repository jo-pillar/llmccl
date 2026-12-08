#!/usr/bin/env python3
"""
分析每个数据块的传输路径和时间信息
从结果 JSON 文件中提取每个 chunk 从源到所有目的地的完整路径
"""

import json
import sys
from collections import defaultdict
from typing import Dict, List, Tuple, Set

def parse_src_chunk(src_chunk_str: str) -> Tuple[int, int]:
    """解析 src_chunk 字符串，例如 "(0, 0)" -> (0, 0)"""
    src_chunk_str = src_chunk_str.strip()
    assert src_chunk_str.startswith("(") and src_chunk_str.endswith(")")
    parts = src_chunk_str[1:-1].split(",")
    return (int(parts[0].strip()), int(parts[1].strip()))

def build_transmission_graph(events: List[Dict]) -> Dict[Tuple[int, int], Dict]:
    """
    构建传输图：从每个 (src_gpu, dst_gpu) 到发送信息的映射
    返回: {(src_gpu, dst_gpu): {epoch, copy, reduce, ...}}
    """
    graph = {}
    for event in events:
        src = event["src_gpu"]
        dst = event["dst_gpu"]
        key = (src, dst)
        if key not in graph:
            graph[key] = []
        graph[key].append(event)
    # 按 epoch 排序
    for key in graph:
        graph[key].sort(key=lambda x: x["epoch"])
    return graph

def find_all_paths(graph: Dict, src_chunk: Tuple[int, int], start_gpu: int, 
                   visited: Set[Tuple[int, int]], path: List[Tuple[int, int, int]], 
                   all_paths: List[List[Tuple[int, int, int]]], target_gpus: Set[int]):
    """
    使用 DFS 找到从 start_gpu 到所有目标 GPU 的所有路径
    path: [(src, dst, epoch), ...]
    """
    # 如果当前节点是目标节点之一，记录路径
    if start_gpu in target_gpus:
        all_paths.append(path.copy())
    
    # 查找所有从 start_gpu 出发的传输
    for (src, dst), events in graph.items():
        if src == start_gpu and (src, dst) not in visited:
            for event in events:
                new_visited = visited.copy()
                new_visited.add((src, dst))
                new_path = path + [(src, dst, event["epoch"])]
                find_all_paths(graph, src_chunk, dst, new_visited, new_path, all_paths, target_gpus)

def analyze_chunk_paths(json_file: str):
    """分析 JSON 文件中每个数据块的传输路径"""
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    # 支持两种文件格式：
    # 1. 结果文件格式: algorithms[0].final_schedule.Schedule.Events
    # 2. 调度文件格式: Schedule.Events
    events_list = []
    
    if "Schedule" in data:
        # 格式2: 直接有 Schedule 字段
        schedule = data["Schedule"]
        events_list = schedule.get("Events", [])
    elif "algorithms" in data and len(data["algorithms"]) > 0:
        # 格式1: 结果文件格式
        algo = data["algorithms"][0]
        if "final_schedule" in algo and "Schedule" in algo["final_schedule"]:
            schedule = algo["final_schedule"]["Schedule"]
            events_list = schedule.get("Events", [])
    
    if not events_list:
        print("错误：未找到调度信息（Events）")
        print("文件应包含 'Schedule.Events' 或 'algorithms[0].final_schedule.Schedule.Events'")
        return
    
    print("=" * 80)
    print(f"分析文件: {json_file}")
    print(f"数据块总数: {len(events_list)}")
    print("=" * 80)
    print()
    
    # 处理每个数据块
    for event_group in events_list:
        src_chunk_str = event_group["src_chunk"]
        src_chunk = parse_src_chunk(src_chunk_str)
        sends = event_group["sends"]
        
        print(f"\n{'='*80}")
        print(f"数据块: {src_chunk_str} (源 GPU: {src_chunk[0]})")
        print(f"{'='*80}")
        
        # 构建传输图
        graph = build_transmission_graph(sends)
        
        # 找到源 GPU
        source_gpu = src_chunk[0]
        
        # 找到所有目标 GPU（所有出现在 dst_gpu 中的 GPU，除了源）
        all_dst_gpus = set()
        for send in sends:
            all_dst_gpus.add(send["dst_gpu"])
        all_dst_gpus.discard(source_gpu)
        
        print(f"\n目标 GPU 集合: {sorted(all_dst_gpus)}")
        print(f"\n传输路径和时间线：")
        print("-" * 80)
        
        # 按 epoch 分组显示传输
        epoch_transmissions = defaultdict(list)
        for send in sends:
            epoch = send["epoch"]
            epoch_transmissions[epoch].append(send)
        
        # 按 epoch 排序
        sorted_epochs = sorted(epoch_transmissions.keys())
        
        # 构建每个 GPU 接收数据的时间线
        gpu_receive_times = defaultdict(list)  # gpu -> [(src, epoch), ...]
        gpu_send_times = defaultdict(list)      # gpu -> [(dst, epoch), ...]
        
        for epoch in sorted_epochs:
            transmissions = epoch_transmissions[epoch]
            print(f"\nEpoch {epoch}:")
            for trans in sorted(transmissions, key=lambda x: (x["src_gpu"], x["dst_gpu"])):
                src = trans["src_gpu"]
                dst = trans["dst_gpu"]
                epoch_time = trans["epoch"]
                copy_flag = "COPY" if trans.get("copy", False) else ""
                reduce_flag = "REDUCE" if trans.get("reduce", False) else ""
                flags = " ".join([f for f in [copy_flag, reduce_flag] if f])
                
                print(f"  GPU {src:2d} -> GPU {dst:2d}  (时间: {epoch_time:8d} ns)  [{flags}]")
                
                gpu_send_times[src].append((dst, epoch_time))
                gpu_receive_times[dst].append((src, epoch_time))
        
        # 为每个目标 GPU 构建从源到它的路径
        print(f"\n{'='*80}")
        print(f"每个目标 GPU 的完整传输路径：")
        print(f"{'='*80}")
        
        for target_gpu in sorted(all_dst_gpus):
            print(f"\n目标 GPU {target_gpu} 的传输路径：")
            
            # 使用 BFS 找到从源到目标的最短路径
            paths = find_paths_bfs(graph, source_gpu, target_gpu)
            
            if not paths:
                print(f"  警告：未找到从 GPU {source_gpu} 到 GPU {target_gpu} 的路径")
                continue
            
            # 显示所有路径（通常只有一条）
            for path_idx, path in enumerate(paths, 1):
                if len(paths) > 1:
                    print(f"  路径 {path_idx}:")
                else:
                    print(f"  路径:")
                
                total_time = 0
                prev_epoch = None
                path_str_parts = []
                time_str_parts = []
                
                for i, (src, dst, epoch) in enumerate(path):
                    path_str_parts.append(f"GPU{src}->GPU{dst}")
                    time_str_parts.append(f"{epoch}ns")
                    if prev_epoch is not None:
                        time_gap = epoch - prev_epoch
                        if time_gap > 0:
                            time_str_parts.append(f"(+{time_gap}ns)")
                    prev_epoch = epoch
                
                path_str = " -> ".join(path_str_parts)
                time_str = " | ".join(time_str_parts)
                
                print(f"    {path_str}")
                print(f"    时间: {time_str}")
                
                if path:
                    start_time = path[0][2]
                    end_time = path[-1][2]
                    print(f"    总时间跨度: {end_time - start_time} ns (从 {start_time}ns 到 {end_time}ns)")
                
                # 显示路径上的所有节点
                nodes_in_path = [source_gpu]
                for _, dst, _ in path:
                    nodes_in_path.append(dst)
                print(f"    经过节点: {' -> '.join([f'GPU{n}' for n in nodes_in_path])}")

def find_paths_bfs(graph: Dict, start: int, target: int) -> List[List[Tuple[int, int, int]]]:
    """
    使用 BFS 找到从 start 到 target 的所有最短路径
    返回: [[(src, dst, epoch), ...], ...]
    """
    from collections import deque
    
    # 构建邻接表：gpu -> [(next_gpu, epoch), ...]
    adj = defaultdict(list)
    for (src, dst), events in graph.items():
        for event in events:
            adj[src].append((dst, event["epoch"]))
    
    # BFS
    queue = deque([(start, [])])
    visited_paths = set()
    all_paths = []
    min_path_length = float('inf')
    
    while queue:
        current, path = queue.popleft()
        
        # 如果路径太长，跳过
        if len(path) > 10:  # 防止无限循环
            continue
        
        # 如果到达目标
        if current == target:
            if len(path) <= min_path_length:
                if len(path) < min_path_length:
                    all_paths = []
                    min_path_length = len(path)
                all_paths.append(path)
            continue
        
        # 探索邻居
        for next_gpu, epoch in adj[current]:
            # 检查是否形成循环（简单检查：不回到路径中的节点）
            if any(p[1] == next_gpu for p in path):
                continue
            
            new_path = path + [(current, next_gpu, epoch)]
            path_key = tuple(new_path)
            
            if path_key not in visited_paths:
                visited_paths.add(path_key)
                queue.append((next_gpu, new_path))
    
    return all_paths

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python3 analyze_chunk_paths.py <json_file1> [json_file2] ...")
        print("示例: python3 analyze_chunk_paths.py custom.json default.json")
        print("      python3 analyze_chunk_paths.py result-custom-nvlink-nic8.json")
        sys.exit(1)
    
    json_files = sys.argv[1:]
    for json_file in json_files:
        print("\n" + "="*80)
        print(f"正在分析文件: {json_file}")
        print("="*80 + "\n")
        analyze_chunk_paths(json_file)
        if json_file != json_files[-1]:
            print("\n" + "="*80 + "\n")
