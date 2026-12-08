import json
import os
import sys
import argparse


def _build_groups_4nodes_32gpus():
    """
    4 节点 32 卡的分组方式：
    - 每组 4 卡，一共 8 组
    - 每个节点有 2 组：
      node0: G0=[0-3],  G1=[4-7]
      node1: G2=[8-11], G3=[12-15]
      node2: G4=[16-19],G5=[20-23]
      node3: G6=[24-27],G7=[28-31]
    """
    groups = []
    for g in range(8):
        base = g * 4
        groups.append(list(range(base, base + 4)))
    return groups


def generate_allgather_schedule_three_step():
    # 1. 定义拓扑结构
    # Groups: G0=[0-3], G1=[4-7], G2=[8-11], G3=[12-15] 
    groups = [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [8, 9, 10, 11],
        [12, 13, 14, 15]
    ]

    # 建立 GPU 到 Group 的映射
    gpu_to_group = {}
    for g_idx, members in enumerate(groups):
        for gpu in members:
            gpu_to_group[gpu] = {'g_id': g_idx, 'members': members}

    # 2. 定义跨组连接规则 (根据你的描述推导出的流向)
    # Key: 当前组 ID
    # Value: {
    #   'stop_neighbor': 直连但不再跨组转发的邻居组 (相对偏移),
    #   'fwd_neighbor':  直连且需要继续转发的邻居组 (相对偏移)
    # }
    # 
    # 依据推导:
    # Chunk 0 (G0) -> 4 (G1, Stop), 8 (G2, Fwd -> 12)
    # Chunk 8 (G2) -> 12 (G3, Stop), 0 (G0, Fwd -> 4)
    # Chunk 12 (G3) -> 8 (G2, Stop), 4 (G1, Fwd -> 0)
    # Chunk 4 (G1) -> 0 (G0, Stop), 12 (G3, Fwd -> 8)
    
    # 每个服务器有8个GPU，分为两组
    topology_rules = {
        0: {'stop': 4, 'fwd': 8},  # G0 连接 G1(4) 和 G2(8)
        1: {'stop': 0, 'fwd': 12}, # G1 连接 G0(0) 和 G3(12)
        2: {'stop': 12,'fwd': 0},  # G2 连接 G3(12) 和 G0(0)
        3: {'stop': 8, 'fwd': 4}   # G3 连接 G2(8) 和 G1(4)
    }

    # 获取某个 GPU 在特定组的对等卡 (同号卡)
    # 例如 GPU 0 在 G1 的对等卡是 4
    def get_peer(src_gpu, target_base_gpu):
        # target_base_gpu 是目标组的第一个 GPU (0, 4, 8, 12)
        # src_gpu % 4 得到组内偏移量
        return target_base_gpu + (src_gpu % 4)

    all_chunks_schedule = []

    # 3. 遍历每个 GPU 作为 Source，生成其 Chunk 的传输路径
    for src in range(16):
        sends = []
        epoch_counter = 0

        # 获取源信息
        src_info = gpu_to_group[src]
        g_id = src_info['g_id']
        src_locals = [x for x in src_info['members'] if x != src]
        
        # 获取邻居规则
        rule = topology_rules[g_id]
        
        # 计算关键节点
        # stop_node: 处于 Stop 路径的直连邻居 (例如 0->4)
        stop_node = get_peer(src, rule['stop'])
        # fwd_node:  处于 Forward 路径的直连邻居 (例如 0->8)
        fwd_node = get_peer(src, rule['fwd'])
        # bridge_target: fwd_node 转发的目标 (例如 8->12)
        # 这里需要查找 fwd_node 所在组的 fwd 规则吗？
        # 不，根据逻辑链：
        # 0->8 (G2), G2 的规则是 fwd->0, stop->12? 不对。
        # 这里的逻辑是固定的：G0->G2->G3。所以 Bridge Target 是 G2 的另一个邻居。
        # G2(8) 连接 0 和 12。既然来自 0，肯定发给 12。
        # 简单计算：fwd_node 所在组的 "非来源" 邻居。
        fwd_node_rule = topology_rules[gpu_to_group[fwd_node]['g_id']]
        # 如果 fwd_node 的 fwd 是 src，那只能发给 stop。反之亦然。
        # 实际上根据对称性，目标总是剩下的那个组。
        # G0->G2->G3. Target is in G3.
        # 计算 G3 的 base
        bridge_target_base = 0
        all_bases = {0, 4, 8, 12}
        used_bases = {groups[g_id][0], rule['stop'], rule['fwd']}
        target_base = list(all_bases - used_bases)[0]
        bridge_target = get_peer(src, target_base)

        # 辅助函数：添加一条发送记录
        def add_send(u, v,epoch):
            nonlocal epoch_counter
            sends.append({
                "copy": True,
                "dst_gpu": v,
                "epoch": epoch,
                "reduce": False,
                "src_gpu": u
            })
            epoch_counter += 1

        # === 阶段 1: Source 发送 (广播) ===
        # 发给 Stop 邻居
        add_send(src, stop_node,0)
        # 发给 Fwd 邻居
        add_send(src, fwd_node,0)
        # 发给 本地邻居
        for l in src_locals:
            add_send(src, l,0)
        
        # === 阶段 2: 邻居处理 (并行发生，但在 List 中按逻辑顺序添加) ===
        
        # A. Stop 邻居收到数据，分发给它的本地卡
        stop_locals = [x for x in gpu_to_group[stop_node]['members'] if x != stop_node]
        for l in stop_locals:
            add_send(stop_node, l,1)
            
        # B. Fwd 邻居收到数据，转发给 Bridge Target，并分发给本地卡
        add_send(fwd_node, bridge_target,200) # 转发
        fwd_locals = [x for x in gpu_to_group[fwd_node]['members'] if x != fwd_node]
        for l in fwd_locals:
            add_send(fwd_node, l,200) # 分发本地

        # === 阶段 3: 远端处理 ===
        
        # Bridge Target 收到数据，分发给它的本地卡
        bridge_locals = [x for x in gpu_to_group[bridge_target]['members'] if x != bridge_target]
        for l in bridge_locals:
            add_send(bridge_target, l,201)

        # 添加到总表
        all_chunks_schedule.append({
            "sends": sends,
            "src_chunk": f"({src}, 0)"
        })

    return all_chunks_schedule


def generate_allgather_schedule_three_step_4nodes_32gpus():
    """
    三步 allgather 算法在 4 节点 32 卡 (8 组、每组 4 卡) 下的扩展版本。

    约定：
    - 仍然是「4 卡一组」的逻辑不变
    - 每个节点有 2 组 (同一节点的一对组互为 stop 邻居)
    - 对于 three_step：
      * stop 邻居：本节点的另一组
      * fwd 邻居：其他节点中与本组“同 parity”的那些组
        例如 GPU0 所在的组是 G0 (node0 的第一组，parity=0)，
        在 4 节点时，它的 fwd 组就是 G2、G4、G6，
        对应 GPU0 的对等卡就是 {8,16,24}。
      * 每个 fwd 组再把数据转发到它的同节点的另一组 (bridge 组)。
    """
    groups = _build_groups_4nodes_32gpus()

    # 建立 GPU 到 Group 的映射
    gpu_to_group = {}
    for g_idx, members in enumerate(groups):
        for gpu in members:
            gpu_to_group[gpu] = {'g_id': g_idx, 'members': members}

    num_groups = len(groups)           # 8
    groups_per_node = 2
    num_nodes = num_groups // groups_per_node  # 4

    def get_node_and_parity(gid):
        node_id = gid // groups_per_node
        parity = gid % groups_per_node   # 0 或 1
        return node_id, parity

    # 获取某个 GPU 在指定组 (gid) 中的“同号卡”
    def get_peer_in_group(src_gpu, target_gid):
        src_info = gpu_to_group[src_gpu]
        src_group_members = src_info['members']
        src_base = src_group_members[0]
        offset = src_gpu - src_base           # 0~3
        target_members = groups[target_gid]
        target_base = target_members[0]
        return target_base + offset

    all_chunks_schedule = []

    # 遍历 32 张卡
    for src in range(32):
        sends = []
        epoch_counter = 0

        src_info = gpu_to_group[src]
        g_id = src_info['g_id']
        src_locals = [x for x in src_info['members'] if x != src]

        node_id, parity = get_node_and_parity(g_id)

        # stop 组：本节点的另一组 (同一节点的 pair 组)
        stop_gid = g_id ^ 1

        # fwd 组：其他节点中，parity 相同的那一组
        fwd_gids = []
        for nid in range(num_nodes):
            if nid == node_id:
                continue
            fwd_gids.append(nid * groups_per_node + parity)

        # 计算具体的 GPU 对等点
        stop_node = get_peer_in_group(src, stop_gid)
        fwd_nodes = [get_peer_in_group(src, fg) for fg in fwd_gids]
        bridge_targets = [get_peer_in_group(src, (fg ^ 1)) for fg in fwd_gids]

        # 辅助函数：添加一条发送记录
        def add_send(u, v, epoch):
            nonlocal epoch_counter
            sends.append({
                "copy": True,
                "dst_gpu": v,
                "epoch": epoch,
                "reduce": False,
                "src_gpu": u
            })
            epoch_counter += 1

        # === 阶段 1: Source 发送 (广播) ===
        # 1) 发给 stop 邻居 (同节点另一组)
        add_send(src, stop_node, 0)
        # 2) 发给所有 fwd 邻居 (其他节点中 parity 相同的那一组)
        for fn in fwd_nodes:
            add_send(src, fn, 0)
        # 3) 发给本组内其他 GPU
        for l in src_locals:
            add_send(src, l, 0)

        # === 阶段 2: 邻居处理 ===

        # A. stop 邻居收到数据，分发给它的本地卡
        stop_locals = [x for x in gpu_to_group[stop_node]['members'] if x != stop_node]
        for l in stop_locals:
            add_send(stop_node, l, 1)

        # B. 每个 fwd 邻居收到数据，转发到对应 bridge 组，并分发给本地卡
        for fwd_node, bridge_target in zip(fwd_nodes, bridge_targets):
            # 转发到 bridge 目标组的同号卡
            add_send(fwd_node, bridge_target, 200)
            # 分发到本地卡
            fwd_locals = [x for x in gpu_to_group[fwd_node]['members'] if x != fwd_node]
            for l in fwd_locals:
                add_send(fwd_node, l, 200)

        # === 阶段 3: 每个远端 bridge 组本地广播 ===
        for bridge_target in bridge_targets:
            bridge_locals = [x for x in gpu_to_group[bridge_target]['members'] if x != bridge_target]
            for l in bridge_locals:
                add_send(bridge_target, l, 201)

        # 整理为一个 chunk 的 schedule
        all_chunks_schedule.append({
            "sends": sends,
            "src_chunk": f"({src}, 0)"
        })

    return all_chunks_schedule

def generate_allgather_schedule_two_step():
    """
    新的两步allgather算法实现：
    第一步：src_gpu 向其他所有组的同号GPU发送数据块，以及向自己的组内GPU发送数据块
    第二步：其他所有组的同号GPU向自己的组内其他3个节点发送数据块
    """
    # 1. 定义拓扑结构
    # Groups: G0=[0-3], G1=[4-7], G2=[8-11], G3=[12-15]
    groups = [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [8, 9, 10, 11],
        [12, 13, 14, 15]
    ]

    # 建立 GPU 到 Group 的映射
    gpu_to_group = {}
    for g_idx, members in enumerate(groups):
        for gpu in members:
            gpu_to_group[gpu] = {'g_id': g_idx, 'members': members}

    # 获取某个 GPU 在特定组的对等卡 (同号卡)
    # 例如 GPU 0 在 G1 的对等卡是 4
    def get_peer(src_gpu, target_base_gpu):
        # target_base_gpu 是目标组的第一个 GPU (0, 4, 8, 12)
        # src_gpu % 4 得到组内偏移量
        return target_base_gpu + (src_gpu % 4)

    all_chunks_schedule = []

    # 2. 遍历每个 GPU 作为 Source，生成其 Chunk 的传输路径
    for src in range(16):
        sends = []

        # 获取源信息
        src_info = gpu_to_group[src]
        src_g_id = src_info['g_id']
        src_locals = [x for x in src_info['members'] if x != src]
        
        # 计算所有组的base GPU (0, 4, 8, 12)
        all_group_bases = [groups[i][0] for i in range(len(groups))]
        # 获取src所在组的base
        src_group_base = all_group_bases[src_g_id]
        # 获取其他3组的base
        other_group_bases = [base for base in all_group_bases if base != src_group_base]

        # 辅助函数：添加一条发送记录
        def add_send(u, v, epoch):
            sends.append({
                "copy": True,
                "dst_gpu": v,
                "epoch": epoch,
                "reduce": False,
                "src_gpu": u
            })

        # === 第一步 (epoch 0): Source 发送 ===
        # 1.1 向其他3组的同号GPU发送数据块
        for target_base in other_group_bases:
            peer_gpu = get_peer(src, target_base)
            add_send(src, peer_gpu, 0)
        
        # 1.2 向自己的组内其他GPU发送数据块
        for local_gpu in src_locals:
            add_send(src, local_gpu, 0)

        # === 第二步 (epoch 1): 其他三个同号GPU向自己的组内其他3个节点发送数据块 ===
        for target_base in other_group_bases:
            peer_gpu = get_peer(src, target_base)
            # 获取peer_gpu所在组的其他GPU（不包括peer_gpu本身）
            peer_info = gpu_to_group[peer_gpu]
            peer_locals = [x for x in peer_info['members'] if x != peer_gpu]
            # peer_gpu向组内其他3个节点发送
            for local_gpu in peer_locals:
                add_send(peer_gpu, local_gpu, 1)

        # 添加到总表
        all_chunks_schedule.append({
            "sends": sends,
            "src_chunk": f"({src}, 0)"
        })

    return all_chunks_schedule


def generate_allgather_schedule_two_step_4nodes_32gpus():
    """
    两步 allgather 算法在 4 节点 32 卡 (8 组、每组 4 卡) 下的扩展版本。

    逻辑与原 16 卡版本相同，只是组数从 4 变成 8：
    - 第一步：src 向「其他所有组」的同号 GPU 发送数据块，以及向自己组内的其他 GPU 发送数据块
    - 第二步：这些同号 GPU 向各自所在组内的其他 3 张卡广播数据块
    """
    # 1. 定义拓扑结构：8 组 × 4 卡
    groups = _build_groups_4nodes_32gpus()

    # 建立 GPU 到 Group 的映射
    gpu_to_group = {}
    for g_idx, members in enumerate(groups):
        for gpu in members:
            gpu_to_group[gpu] = {'g_id': g_idx, 'members': members}

    # 获取某个 GPU 在指定组的对等卡 (同号卡)
    def get_peer(src_gpu, target_gid):
        src_info = gpu_to_group[src_gpu]
        src_members = src_info['members']
        src_base = src_members[0]
        offset = src_gpu - src_base  # 0~3

        target_members = groups[target_gid]
        target_base = target_members[0]
        return target_base + offset

    all_chunks_schedule = []
    num_groups = len(groups)  # 8

    # 2. 遍历每个 GPU 作为 Source，生成其 Chunk 的传输路径
    for src in range(32):
        sends = []

        # 获取源信息
        src_info = gpu_to_group[src]
        src_g_id = src_info['g_id']
        src_locals = [x for x in src_info['members'] if x != src]

        # 所有组 ID
        all_group_ids = list(range(num_groups))
        # 除自身组外的所有其他组
        other_group_ids = [gid for gid in all_group_ids if gid != src_g_id]

        # 辅助函数：添加一条发送记录
        def add_send(u, v, epoch):
            sends.append({
                "copy": True,
                "dst_gpu": v,
                "epoch": epoch,
                "reduce": False,
                "src_gpu": u
            })

        # === 第一步 (epoch 0): Source 发送 ===
        # 1.1 向其他所有组的同号 GPU 发送数据块
        for tgt_gid in other_group_ids:
            peer_gpu = get_peer(src, tgt_gid)
            add_send(src, peer_gpu, 0)

        # 1.2 向自己的组内其他 GPU 发送数据块
        for local_gpu in src_locals:
            add_send(src, local_gpu, 0)

        # === 第二步 (epoch 1): 其他组的同号 GPU 向自己的组内其他 3 个节点发送数据块 ===
        for tgt_gid in other_group_ids:
            peer_gpu = get_peer(src, tgt_gid)
            peer_info = gpu_to_group[peer_gpu]
            peer_locals = [x for x in peer_info['members'] if x != peer_gpu]
            for local_gpu in peer_locals:
                add_send(peer_gpu, local_gpu, 1)

        # 添加到总表
        all_chunks_schedule.append({
            "sends": sends,
            "src_chunk": f"({src}, 0)"
        })

    return all_chunks_schedule

def generate_output_with_template(template_path, schedule_data, output_path="three_step.json"):
    """
    基于模板文件生成输出，替换 Schedule 字段
    
    Args:
        template_path: 模板文件路径
        schedule_data: 调度数据（Events数组格式）
        output_path: 输出文件路径，如果为None则打印到stdout
    """
    # 读取模板文件
    with open(template_path, 'r') as f:
        template = json.load(f)
    
    # 替换 Schedule.Events 字段
    if len(template.get("algorithms", [])) > 0:
        if "final_schedule" in template["algorithms"][0]:
            if "Schedule" in template["algorithms"][0]["final_schedule"]:
                template["algorithms"][0]["final_schedule"]["Schedule"]["Events"] = schedule_data
            else:
                # 如果 Schedule 不存在，创建它
                template["algorithms"][0]["final_schedule"]["Schedule"] = {
                    "Events": schedule_data
                }
    
    # 输出
    output_json = json.dumps(template, indent=2)
    if output_path:
        with open(output_path, 'w') as f:
            f.write(output_json)
        print(f"已保存到: {output_path}")
    else:
        print(output_json)
    
    return template

def generate_algorithm_for_config(config_path, template_path, algorithm_type, output_path):
    """
    为指定配置文件生成自定义算法
    
    Args:
        config_path: 配置文件路径
        template_path: 模板文件路径
        algorithm_type: 算法类型 (two_step, three_step, two_step_4n32, three_step_4n32)
        output_path: 输出文件路径
    """
    # 读取配置文件
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # 读取模板
    with open(template_path, 'r') as f:
        template = json.load(f)
    
    # 获取消息大小
    message_size_bytes = config.get("coll", {}).get("byte", 0)
    
    # 获取拓扑信息
    hosts_config = config.get("hosts", {})
    host_num = hosts_config.get("host_num", 2)
    host_gpu_num = hosts_config.get("host_gpu_num", 8)
    host_nic_num = hosts_config.get("host_nic_num", 8)
    
    # 生成调度
    if algorithm_type == "two_step":
        schedule_data = generate_allgather_schedule_two_step()
    elif algorithm_type == "three_step":
        schedule_data = generate_allgather_schedule_three_step()
    elif algorithm_type == "two_step_4n32":
        schedule_data = generate_allgather_schedule_two_step_4nodes_32gpus()
    elif algorithm_type == "three_step_4n32":
        schedule_data = generate_allgather_schedule_three_step_4nodes_32gpus()
    else:
        raise ValueError(f"未知的算法类型: {algorithm_type}")
    
    # 生成 init_devs 和 chunk_sizes
    num_gpus = host_num * host_gpu_num
    chunk_sizes = []
    init_devs = []
    
    for gpu_id in range(num_gpus):
        chunk_id = 0
        chunk_sizes.append([[gpu_id, chunk_id], message_size_bytes])
        
        # 计算 device_id
        host_id = gpu_id // host_gpu_num
        local_gpu_id = gpu_id % host_gpu_num
        device_id = host_id * (host_gpu_num + host_nic_num) + local_gpu_id
        init_devs.append([[gpu_id, chunk_id], [device_id]])
    
    # 更新模板
    if len(template.get("algorithms", [])) > 0:
        if "final_schedule" in template["algorithms"][0]:
            if "Schedule" in template["algorithms"][0]["final_schedule"]:
                schedule_obj = template["algorithms"][0]["final_schedule"]["Schedule"]
                schedule_obj["Events"] = schedule_data
                schedule_obj["chunk_sizes"] = chunk_sizes
                schedule_obj["init_devs"] = init_devs
            else:
                template["algorithms"][0]["final_schedule"]["Schedule"] = {
                    "Events": schedule_data,
                    "chunk_sizes": chunk_sizes,
                    "init_devs": init_devs
                }
        else:
            template["algorithms"][0]["final_schedule"] = {
                "Schedule": {
                    "Events": schedule_data,
                    "chunk_sizes": chunk_sizes,
                    "init_devs": init_devs
                }
            }
        
        # 更新 chunk_size_B
        template["algorithms"][0]["chunk_size_B"] = message_size_bytes
    
    # 更新根级别字段
    if "chunk_size_byte" in template:
        template["chunk_size_byte"] = message_size_bytes
    
    template["coll_name"] = "allgather"
    template["ngpus"] = num_gpus
    
    # 保存文件
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(template, f, indent=2)
    
    return output_path


def batch_generate_algorithms(configs_dir, template_path, output_dir, algorithms=None, message_sizes=None):
    """
    批量为配置目录中的所有配置文件生成自定义算法
    
    Args:
        configs_dir: 配置文件目录
        template_path: 模板文件路径
        output_dir: 输出目录
        algorithms: 要生成的算法列表，None 表示生成所有
        message_sizes: 要处理的消息大小列表，None 表示处理所有
    """
    import re
    
    if algorithms is None:
        algorithms = ['two_step', 'three_step']
    
    # 获取所有配置文件
    config_files = sorted([f for f in os.listdir(configs_dir) if f.endswith('-config.json')])
    
    print(f"在 {configs_dir} 中找到 {len(config_files)} 个配置文件")
    print(f"将生成算法类型: {', '.join(algorithms)}")
    print("=" * 80)
    
    generated_count = 0
    skipped_count = 0
    
    for config_file in config_files:
        config_path = os.path.join(configs_dir, config_file)
        
        # 从文件名提取消息大小
        match = re.match(r'(\d+)B-', config_file)
        if not match:
            print(f"警告: 无法从文件名提取消息大小: {config_file}，跳过")
            skipped_count += 1
            continue
        
        message_size = int(match.group(1))
        
        # 检查消息大小过滤
        if message_sizes and message_size not in message_sizes:
            skipped_count += 1
            continue
        
        print(f"\n处理: {config_file} (消息大小: {message_size} 字节)")
        
        # 生成文件名前缀
        base_name = config_file.replace('-config.json', '')
        
        # 为每种算法类型生成
        for algo_type in algorithms:
            output_file = os.path.join(output_dir, f"{base_name}-{algo_type}.json")
            
            try:
                generate_algorithm_for_config(
                    config_path,
                    template_path,
                    algo_type,
                    output_file
                )
                print(f"  ✓ 已生成 {algo_type}: {output_file}")
                generated_count += 1
            except Exception as e:
                print(f"  ✗ 生成 {algo_type} 失败: {e}")
        
        print("-" * 80)
    
    print(f"\n生成完成:")
    print(f"  已生成: {generated_count} 个算法文件")
    print(f"  已跳过: {skipped_count} 个配置")
    print(f"  输出目录: {output_dir}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="生成自定义 AllGather 算法调度",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 单个文件生成
  %(prog)s single two_step output.json
  
  # 批量生成
  %(prog)s batch --configs-dir ./results/configs --output-dir ./results/custom_algos
  
  # 批量生成特定算法
  %(prog)s batch --configs-dir ./configs --output-dir ./output --algorithms two_step
  
  # 批量生成特定消息大小
  %(prog)s batch --configs-dir ./configs --output-dir ./output --message-sizes 1024 4096
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='命令')
    
    # 单个文件生成命令
    single_parser = subparsers.add_parser('single', help='为单个配置生成算法')
    single_parser.add_argument('algorithm', 
                              choices=['two_step', 'three_step', 'two_step_4n32', 'three_step_4n32'],
                              help='算法类型')
    single_parser.add_argument('output', help='输出文件路径')
    single_parser.add_argument('--config', help='配置文件路径（可选，用于自动设置参数）')
    single_parser.add_argument('--template', default='./templete.json', help='模板文件路径')
    
    # 批量生成命令
    batch_parser = subparsers.add_parser('batch', help='批量为多个配置生成算法')
    batch_parser.add_argument('--configs-dir', required=True, help='配置文件目录')
    batch_parser.add_argument('--output-dir', required=True, help='输出目录')
    batch_parser.add_argument('--template', default='./templete.json', help='模板文件路径')
    batch_parser.add_argument('--algorithms', nargs='+', 
                             choices=['two_step', 'three_step', 'two_step_4n32', 'three_step_4n32'],
                             default=['two_step', 'three_step'],
                             help='要生成的算法类型')
    batch_parser.add_argument('--message-sizes', nargs='+', type=int,
                             help='只处理指定消息大小的配置')
    
    args = parser.parse_args()
    
    if args.command == 'single':
        # 单个文件生成模式
        template_path = args.template
        if not os.path.exists(template_path):
            print(f"错误: 模板文件 {template_path} 不存在")
            sys.exit(1)
        
        if args.config:
            # 使用配置文件模式
            print(f"=== 根据配置文件生成 {args.algorithm} 算法 ===")
            generate_algorithm_for_config(args.config, template_path, args.algorithm, args.output)
            print(f"已生成: {args.output}")
        else:
            # 原始模式（仅生成调度）
            if args.algorithm == "two_step":
                print("=== 使用两步算法 (16 GPU / 4 组) ===")
                schedule = generate_allgather_schedule_two_step()
            elif args.algorithm == "three_step_4n32":
                print("=== 使用三步算法 (4 节点 32 GPU / 8 组) ===")
                schedule = generate_allgather_schedule_three_step_4nodes_32gpus()
            elif args.algorithm == "two_step_4n32":
                print("=== 使用两步算法 (4 节点 32 GPU / 8 组) ===")
                schedule = generate_allgather_schedule_two_step_4nodes_32gpus()
            else:
                print("=== 使用原始三步算法 (16 GPU / 4 组) ===")
                schedule = generate_allgather_schedule_three_step()
            
            generate_output_with_template(template_path, schedule, args.output)
            print(f"已生成: {args.output}")
    
    elif args.command == 'batch':
        # 批量生成模式
        if not os.path.exists(args.template):
            print(f"错误: 模板文件 {args.template} 不存在")
            sys.exit(1)
        
        if not os.path.exists(args.configs_dir):
            print(f"错误: 配置目录 {args.configs_dir} 不存在")
            sys.exit(1)
        
        os.makedirs(args.output_dir, exist_ok=True)
        
        batch_generate_algorithms(
            args.configs_dir,
            args.template,
            args.output_dir,
            args.algorithms,
            args.message_sizes
        )
    
    else:
        parser.print_help()
        sys.exit(1)