# 1. 在自定义拓扑上运行syccl
> cd build && python scripts/runexp.py custom-nvlink ./results/ 1.0 # 2机16卡allgather 会自动创建对应节点和集合通信原语的路径
> cd build && python scripts/runexp.py custom-nvlink-32 ./results/ 1.0 # 2机16卡allgather
# 生成自定义allgather 算法
> python custom_allgather.py batch --configs-dir ./build/results/custom-nvlink-2hosts-8gpu-8nic-pod/ag/configs --output-dir ./build/results/custom-nvlink-2hosts-8gpu-8nic-pod/ag/custom_algos
# 运行resim 评估
> python run_custom_resim.py batch --base-dir ./build/results/custom-nvlink-2hosts-8gpu-8nic-pod/ag/