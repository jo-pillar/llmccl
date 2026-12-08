#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统计JSON文件中Events中每个GPU对的发送次数
GPU对是有顺序的，即(src_gpu, dst_gpu)和(dst_gpu, src_gpu)是不同的
同时统计跨服务器传输给同一GPU的次数（当GPU ID绝对值相差>=8时视为跨服务器）
"""

import json
from collections import defaultdict
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
# 设置中文字体支持
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS', 'Liberation Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
try:
    import seaborn as sns
    sns.set_style("whitegrid")
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False
    print("提示: 未安装seaborn，将使用matplotlib绘制热力图", file=sys.stderr)


def is_cross_server(src_gpu, dst_gpu):
    """
    判断两个GPU是否位于不同的服务器
    当GPU ID的绝对值相差>=8时，视为跨服务器
    
    Args:
        src_gpu: 源GPU ID
        dst_gpu: 目标GPU ID
    
    Returns:
        bool: True表示跨服务器，False表示同服务器
    """
    return src_gpu//8!=dst_gpu//8


def count_gpu_pairs(json_file_path):
    """
    统计JSON文件中Events中每个GPU对的发送次数
    同时统计跨服务器传输给同一GPU的次数
    
    Args:
        json_file_path: JSON文件路径
    
    Returns:
        tuple: (gpu_pair_counts, cross_server_counts)
            - gpu_pair_counts: GPU对到发送次数的映射，键为(src_gpu, dst_gpu)元组
            - cross_server_counts: 跨服务器传输给同一GPU的次数，键为dst_gpu
    """
    # 使用defaultdict自动初始化为0
    gpu_pair_counts = defaultdict(int)
    cross_server_counts = defaultdict(int)  # 按目标GPU统计跨服务器传输次数
    
    # 读取JSON文件
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"错误: 文件 '{json_file_path}' 不存在", file=sys.stderr)
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"错误: JSON解析失败 - {e}", file=sys.stderr)
        sys.exit(1)
    
    # 遍历所有算法
    if 'algorithms' not in data:
        print("警告: JSON文件中没有找到 'algorithms' 字段", file=sys.stderr)
        return gpu_pair_counts, cross_server_counts
    
    for alg_idx, algorithm in enumerate(data['algorithms']):
        # 获取Events
        try:
            events = algorithm.get('final_schedule', {}).get('Schedule', {}).get('Events', [])
        except (AttributeError, KeyError):
            print(f"警告: 算法 {alg_idx} 中没有找到 Events", file=sys.stderr)
            continue
        
        # 遍历所有Events
        for event in events:
            # 获取sends数组
            sends = event.get('sends', [])
            
            # 统计每个send中的GPU对
            for send in sends:
                src_gpu = send.get('src_gpu')
                dst_gpu = send.get('dst_gpu')
                
                if src_gpu is not None and dst_gpu is not None:
                    # GPU对是有顺序的，使用元组作为键
                    gpu_pair = (src_gpu, dst_gpu)
                    gpu_pair_counts[gpu_pair] += 1
                    
                    # 如果是跨服务器传输，统计给同一GPU的次数
                    if is_cross_server(src_gpu, dst_gpu):
                        cross_server_counts[dst_gpu] += 1
        return gpu_pair_counts, cross_server_counts


def print_results(gpu_pair_counts, cross_server_counts):
    """
    打印统计结果
    
    Args:
        gpu_pair_counts: GPU对到发送次数的映射
        cross_server_counts: 跨服务器传输给同一GPU的次数
    """
    if not gpu_pair_counts:
        print("没有找到任何GPU对")
        return
    
    # 按GPU对排序（先按src_gpu，再按dst_gpu）
    sorted_pairs = sorted(gpu_pair_counts.items(), key=lambda x: (x[0][0], x[0][1]))
    
    print("=" * 60)
    print("GPU对发送次数统计:")
    print("-" * 60)
    print(f"{'源GPU':<8} {'目标GPU':<8} {'发送次数':<10} {'是否跨服务器':<15}")
    print("-" * 60)
    
    for (src_gpu, dst_gpu), count in sorted_pairs:
        is_cross = "是" if is_cross_server(src_gpu, dst_gpu) else "否"
        print(f"{src_gpu:<8} {dst_gpu:<8} {count:<10} {is_cross:<15}")
    
    print("-" * 60)
    print(f"总计: {len(gpu_pair_counts)} 个不同的GPU对")
    print(f"总发送次数: {sum(gpu_pair_counts.values())}")
    
    # 打印跨服务器传输统计
    if cross_server_counts:
        print("\n" + "=" * 60)
        print("跨服务器传输给同一GPU的次数统计:")
        print("(GPU ID绝对值相差>=8视为跨服务器)")
        print("-" * 60)
        print(f"{'目标GPU':<10} {'跨服务器接收次数':<20}")
        print("-" * 60)
        
        # 按目标GPU排序
        sorted_cross = sorted(cross_server_counts.items(), key=lambda x: x[0])
        for dst_gpu, count in sorted_cross:
            print(f"{dst_gpu:<10} {count:<20}")
        
        print("-" * 60)
        print(f"总计: {len(cross_server_counts)} 个GPU接收跨服务器传输")
        print(f"跨服务器总传输次数: {sum(cross_server_counts.values())}")
    else:
        print("\n" + "=" * 60)
        print("跨服务器传输统计:")
        print("未发现跨服务器传输（所有GPU对的ID差值都<8）")


def plot_heatmap(gpu_pair_counts, output_file=None):
    """
    绘制GPU对发送次数的热力图
    
    Args:
        gpu_pair_counts: GPU对到发送次数的映射
        output_file: 输出文件路径，如果为None则显示图像
    """
    if not gpu_pair_counts:
        print("没有数据可以绘制热力图")
        return
    
    # 找到所有出现的GPU ID
    all_gpus = set()
    for (src_gpu, dst_gpu) in gpu_pair_counts.keys():
        all_gpus.add(src_gpu)
        all_gpus.add(dst_gpu)
    
    if not all_gpus:
        print("没有找到任何GPU")
        return
    
    # 确定GPU ID的范围
    min_gpu = min(all_gpus)
    max_gpu = max(all_gpus)
    num_gpus = max_gpu - min_gpu + 1
    
    # 创建矩阵：行表示源GPU，列表示目标GPU
    matrix = np.zeros((num_gpus, num_gpus), dtype=int)
    
    # 填充矩阵
    for (src_gpu, dst_gpu), count in gpu_pair_counts.items():
        row = src_gpu - min_gpu
        col = dst_gpu - min_gpu
        matrix[row, col] = count
    
    # 创建GPU标签
    gpu_labels = [str(i) for i in range(min_gpu, max_gpu + 1)]
    
    # 绘制热力图
    fig, ax = plt.subplots(figsize=(max(10, num_gpus * 0.8), max(8, num_gpus * 0.7)))
    
    if HAS_SEABORN:
        # 使用seaborn绘制更美观的热力图
        sns.heatmap(matrix, 
                   annot=True, 
                   fmt='d', 
                   cmap='YlOrRd', 
                   xticklabels=gpu_labels,
                   yticklabels=gpu_labels,
                   cbar_kws={'label': '发送次数'},
                   linewidths=0.5,
                   linecolor='gray',
                   ax=ax)
    else:
        # 使用matplotlib绘制
        im = ax.imshow(matrix, cmap='YlOrRd', aspect='auto')
        
        # 设置刻度
        ax.set_xticks(np.arange(num_gpus))
        ax.set_yticks(np.arange(num_gpus))
        ax.set_xticklabels(gpu_labels)
        ax.set_yticklabels(gpu_labels)
        
        # 添加数值标注
        for i in range(num_gpus):
            for j in range(num_gpus):
                if matrix[i, j] > 0:
                    text = ax.text(j, i, int(matrix[i, j]),
                                 ha="center", va="center", color="black", fontsize=8)
        
        # 添加颜色条
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('发送次数', rotation=270, labelpad=20)
    
    ax.set_xlabel('目标GPU', fontsize=12, fontweight='bold')
    ax.set_ylabel('源GPU', fontsize=12, fontweight='bold')
    ax.set_title('GPU对发送次数热力图', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"热力图已保存到: {output_file}")
    else:
        plt.show()
    
    plt.close()


def main():
    """主函数"""
    if len(sys.argv) < 2:
        print("用法: python count_gpu_pairs.py <json_file_path> [--save] [--plot] [--plot-file <output_file>]")
        print("示例: python count_gpu_pairs.py build/result-default-nvlink-nic8.json")
        print("      python count_gpu_pairs.py build/result-default-nvlink-nic8.json --plot")
        print("      python count_gpu_pairs.py build/result-default-nvlink-nic8.json --plot-file heatmap.png")
        sys.exit(1)
    
    json_file_path = sys.argv[1]
    
    # 解析命令行参数
    save_json = '--save' in sys.argv
    plot_heatmap_flag = '--plot' in sys.argv or '--plot-file' in sys.argv
    
    # 获取热力图输出文件
    plot_output_file = None
    if '--plot-file' in sys.argv:
        idx = sys.argv.index('--plot-file')
        if idx + 1 < len(sys.argv):
            plot_output_file = sys.argv[idx + 1]
        else:
            plot_output_file = json_file_path.replace('.json', '_heatmap.png')
    elif plot_heatmap_flag and '--plot-file' not in sys.argv:
        # 如果只有--plot，默认保存到文件
        plot_output_file = json_file_path.replace('.json', '_heatmap.png')
    
    # 统计GPU对
    gpu_pair_counts, cross_server_counts = count_gpu_pairs(json_file_path)
    
    # 打印结果
    print_results(gpu_pair_counts, cross_server_counts)
    
    # 可选：将结果保存到JSON文件
    if save_json:
        output_file = json_file_path.replace('.json', '_gpu_pairs_count.json')
        result_dict = {
            'gpu_pairs': {f"{src}-{dst}": count for (src, dst), count in gpu_pair_counts.items()},
            'cross_server_counts': {str(dst): count for dst, count in cross_server_counts.items()},
            'summary': {
                'total_pairs': len(gpu_pair_counts),
                'total_sends': sum(gpu_pair_counts.values()),
                'total_cross_server_gpus': len(cross_server_counts),
                'total_cross_server_sends': sum(cross_server_counts.values())
            }
        }
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result_dict, f, indent=2, ensure_ascii=False)
        print(f"\n结果已保存到: {output_file}")
    
    # 可选：绘制热力图
    if plot_heatmap_flag:
        plot_heatmap(gpu_pair_counts, plot_output_file)


if __name__ == '__main__':
    main()
