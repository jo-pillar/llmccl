#!/usr/bin/env python3
"""
运行 resim 评估工具
对 SyCCL 求解器生成的算法和自定义算法进行性能评估和对比
"""
import json
import os
import subprocess
import re
import sys
import argparse
from pathlib import Path


def extract_time_from_result(result_path):
    """从结果文件中提取时间"""
    try:
        with open(result_path, 'r') as f:
            data = json.load(f)
        
        # Resim 输出格式: 直接有 Time 字段
        if "Time" in data:
            return data["Time"]
        
        # Solve 输出格式: algorithms[0].time
        if "algorithms" in data and len(data["algorithms"]) > 0:
            return data["algorithms"][0].get("time", None)
        
        return None
    except Exception as e:
        print(f"  警告: 无法读取时间从 {result_path}: {e}")
        return None


def call_resim(config_path, input_file, output_file, synthesize_path="./build/synthesize"):
    """调用 resim 接口进行模拟"""
    cmd = [
        synthesize_path,
        "-f", config_path,
        "resim",
        "-i", input_file,
        "-o", output_file
    ]
    
    print(f"  执行 {cmd}: {os.path.basename(input_file)} -> {os.path.basename(output_file)}")
    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            timeout=300  # 5分钟超时
        )
        return True
    except subprocess.TimeoutExpired:
        print(f"  ✗ 超时")
        return False
    except subprocess.CalledProcessError as e:
        print(f"  ✗ 失败: {e.stderr[:200] if e.stderr else 'Unknown error'}")
        return False


def compare_results(syccl_time, custom_times, algo_names):
    """对比结果并生成报告"""
    print("\n" + "=" * 80)
    print("性能对比结果:")
    print("=" * 80)
    
    if syccl_time is None:
        print("⚠ SyCCL 结果不可用")
        syccl_time = float('inf')
    else:
        print(f"SyCCL 求解器:  {syccl_time:.6f} μs")
    
    for algo_name, custom_time in zip(algo_names, custom_times):
        if custom_time is None:
            print(f"{algo_name:15s}: 结果不可用")
        else:
            if syccl_time != float('inf'):
                ratio = (custom_time / syccl_time - 1) * 100
                symbol = "↑" if ratio > 0 else "↓"
                print(f"{algo_name:15s}: {custom_time:.6f} μs ({symbol} {abs(ratio):.2f}%)")
            else:
                print(f"{algo_name:15s}: {custom_time:.6f} μs")
    
    print("=" * 80)


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="运行 resim 评估，对比 SyCCL 和自定义算法的性能",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 评估单个配置
  %(prog)s single --config ./config.json --syccl-result ./result.json --custom-algos ./custom/*.json
  
  # 批量评估目录中的所有配置
  %(prog)s batch --base-dir ./results/experiment/ag
  
  # 指定自定义算法目录
  %(prog)s batch --base-dir ./results --custom-dir ./my_custom_algos
  
  # 只评估特定消息大小
  %(prog)s batch --base-dir ./results --message-sizes 1024 4096
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='命令')
    
    # 单个评估命令
    single_parser = subparsers.add_parser('single', help='评估单个配置')
    single_parser.add_argument('--config', required=True, help='配置文件路径')
    single_parser.add_argument('--syccl-result', required=True, help='SyCCL 结果文件路径')
    single_parser.add_argument('--custom-algos', nargs='+', required=True, help='自定义算法文件路径')
    single_parser.add_argument('--output-dir', default='./resim_results', help='输出目录')
    single_parser.add_argument('--synthesize', default='./build/synthesize', help='synthesize 路径')
    
    # 批量评估命令
    batch_parser = subparsers.add_parser('batch', help='批量评估目录')
    batch_parser.add_argument('--base-dir', required=True, help='基础目录（包含 configs/ 子目录）')
    batch_parser.add_argument('--custom-dir', help='自定义算法目录（默认: $base_dir/custom_algos）')
    batch_parser.add_argument('--output-dir', help='输出目录（默认: $base_dir/resim_results）')
    batch_parser.add_argument('--synthesize', default='./build/synthesize', help='synthesize 路径')
    batch_parser.add_argument('--message-sizes', nargs='+', type=int, help='只评估指定消息大小')
    batch_parser.add_argument('--skip-syccl', action='store_true', help='跳过 SyCCL 结果的 resim')
    
    return parser.parse_args()


def evaluate_single(config_path, syccl_result_path, custom_algo_paths, output_dir, synthesize_path):
    """评估单个配置"""
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"配置文件: {config_path}")
    print(f"SyCCL 结果: {syccl_result_path}")
    print(f"自定义算法: {len(custom_algo_paths)} 个")
    print()
    
    # Resim SyCCL 结果
    syccl_resim_path = os.path.join(output_dir, "syccl-resim.json")
    print("评估 SyCCL 求解器结果...")
    success = call_resim(config_path, syccl_result_path, syccl_resim_path, synthesize_path)
    syccl_time = extract_time_from_result(syccl_resim_path) if success else None
    
    # Resim 自定义算法
    custom_times = []
    algo_names = []
    
    for custom_algo_path in custom_algo_paths:
        algo_name = os.path.basename(custom_algo_path).replace('.json', '')
        algo_names.append(algo_name)
        
        custom_resim_path = os.path.join(output_dir, f"{algo_name}-resim.json")
        print(f"\n评估自定义算法: {algo_name}")
        success = call_resim(config_path, custom_algo_path, custom_resim_path, synthesize_path)
        custom_time = extract_time_from_result(custom_resim_path) if success else None
        custom_times.append(custom_time)
    
    # 对比结果
    compare_results(syccl_time, custom_times, algo_names)


def evaluate_batch(base_dir, custom_dir, output_dir, synthesize_path, message_sizes, skip_syccl):
    """批量评估"""
    configs_dir = os.path.join(base_dir, "configs")
    if custom_dir is None:
        custom_dir = os.path.join(base_dir, "custom_algos")
    if output_dir is None:
        output_dir = os.path.join(base_dir, "resim_results")
    
    print(f"配置信息:")
    print(f"  Base 目录:      {base_dir}")
    print(f"  配置目录:       {configs_dir}")
    print(f"  自定义算法目录: {custom_dir}")
    print(f"  输出目录:       {output_dir}")
    print(f"  Synthesize:     {synthesize_path}")
    if message_sizes:
        print(f"  消息大小过滤:   {message_sizes}")
    if skip_syccl:
        print(f"  跳过 SyCCL:     是")
    print()
    
    # 检查目录
    if not os.path.exists(configs_dir):
        print(f"错误: 配置目录不存在: {configs_dir}")
        sys.exit(1)
    
    if not os.path.exists(custom_dir):
        print(f"错误: 自定义算法目录不存在: {custom_dir}")
        sys.exit(1)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取所有配置文件
    config_files = sorted([f for f in os.listdir(configs_dir) if f.endswith('-config.json')])
    print(f"找到 {len(config_files)} 个配置文件")
    print("=" * 80)
    
    # 汇总结果
    all_results = []
    
    for config_file in config_files:
        # 提取消息大小
        match = re.match(r'(\d+)B-', config_file)
        if not match:
            print(f"警告: 无法提取消息大小: {config_file}，跳过")
            continue
        
        message_size = int(match.group(1))
        
        # 检查过滤
        if message_sizes and message_size not in message_sizes:
            continue
        
        print(f"\n{'=' * 80}")
        print(f"处理: {config_file} (消息大小: {message_size} 字节)")
        print('=' * 80)
        
        config_path = os.path.join(configs_dir, config_file)
        base_name = config_file.replace('-config.json', '')
        
        # 找到对应的 SyCCL 结果文件
        syccl_result_path = os.path.join(base_dir, f"{base_name}-result.json")
        
        # 找到对应的自定义算法文件
        custom_algo_paths = []
        for algo_type in ['two_step', 'three_step', 'two_step_4n32', 'three_step_4n32']:
            algo_file = os.path.join(custom_dir, f"{base_name}-{algo_type}.json")
            if os.path.exists(algo_file):
                custom_algo_paths.append(algo_file)
        
        if not custom_algo_paths:
            print(f"  警告: 未找到自定义算法文件，跳过")
            continue
        
        # 创建输出子目录
        result_output_dir = os.path.join(output_dir, base_name)
        os.makedirs(result_output_dir, exist_ok=True)
        
        # Resim SyCCL 结果
        syccl_time = None
        if not skip_syccl:
            if os.path.exists(syccl_result_path):
                syccl_resim_path = os.path.join(result_output_dir, "syccl-resim.json")
                print("\n评估 SyCCL 求解器结果...")
                success = call_resim(config_path, syccl_result_path, syccl_resim_path, synthesize_path)
                syccl_time = extract_time_from_result(syccl_resim_path) if success else None
            else:
                print(f"\n  警告: SyCCL 结果文件不存在: {syccl_result_path}")
        
        # Resim 自定义算法
        custom_times = []
        algo_names = []
        
        for custom_algo_path in custom_algo_paths:
            algo_type = None
            for at in ['two_step', 'three_step', 'two_step_4n32', 'three_step_4n32']:
                if f"-{at}.json" in custom_algo_path:
                    algo_type = at
                    break
            
            algo_names.append(algo_type or "unknown")
            
            custom_resim_path = os.path.join(result_output_dir, f"{algo_type}-resim.json")
            print(f"\n评估自定义算法: {algo_type}")
            success = call_resim(config_path, custom_algo_path, custom_resim_path, synthesize_path)
            custom_time = extract_time_from_result(custom_resim_path) if success else None
            custom_times.append(custom_time)
        
        # 对比结果
        compare_results(syccl_time, custom_times, algo_names)
        
        # 记录结果
        all_results.append({
            'config': config_file,
            'message_size': message_size,
            'syccl_time': syccl_time,
            'custom_times': dict(zip(algo_names, custom_times))
        })
    
    # 生成汇总报告
    print("\n" + "=" * 80)
    print("汇总报告")
    print("=" * 80)
    
    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"汇总结果已保存到: {summary_path}")
    
    # 打印表格
    print("\n配置                          | 消息大小    | SyCCL (μs) | two_step (μs) | three_step (μs)")
    print("-" * 100)
    for result in all_results:
        config_name = result['config'].replace('-prune=small-config.json', '')
        msg_size = result['message_size']
        syccl = f"{result['syccl_time']:.2f}" if result['syccl_time'] else "N/A"
        
        two_step = result['custom_times'].get('two_step')
        two_step_str = f"{two_step:.2f}" if two_step else "N/A"
        
        three_step = result['custom_times'].get('three_step')
        three_step_str = f"{three_step:.2f}" if three_step else "N/A"
        
        print(f"{config_name:30s} | {msg_size:11d} | {syccl:10s} | {two_step_str:13s} | {three_step_str:14s}")


def main():
    args = parse_arguments()
    
    if args.command == 'single':
        # 单个评估
        evaluate_single(
            args.config,
            args.syccl_result,
            args.custom_algos,
            args.output_dir,
            args.synthesize
        )
    
    elif args.command == 'batch':
        # 批量评估
        evaluate_batch(
            args.base_dir,
            args.custom_dir,
            args.output_dir,
            args.synthesize,
            args.message_sizes,
            args.skip_syccl
        )
    
    else:
        print("错误: 必须指定命令 (single 或 batch)")
        sys.exit(1)


if __name__ == "__main__":
    main()
