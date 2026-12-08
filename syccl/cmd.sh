
# 生成two_step.json的allgather schedule
python3 custom_allgather.py two_step result_two_step.json
# 分析路径均衡程度
python count_gpu_pairs.py result_two_step.json
# 重新模拟two_step.json
./build/synthesize -f ./config/default_nvlink.json resim  -i result_two_step.json -o twostep.json
# 分析发送路径和时间
python3 analyze_chunk_paths.py twostep.json 
# 按时间排序发送时间
cat two_step.txt |grep "\[COPY\]" | awk '{match($0, /时间:[[:space:]]+([0-9]+)/, a); printf "%010d %s\n", a[1] ? a[1] : 0, $0}' | sort -n | sed 's/^[0-9]* //' >sort_two_step.txt



# 生成syccl的调度文件
./build/synthesize -f ./config/default_nvlink.json solve
python count_gpu_pairs.py result-default-nvlink-nic8.json
./build/synthesize -f ./config/default_nvlink.json resim  -i result-default-nvlink-nic8.json -o default.json
# 分析发送路径和时间
python3 analyze_chunk_paths.py default.json
# 按时间排序发送时间
cat default.txt |grep "\[COPY\]" | awk '{match($0, /时间:[[:space:]]+([0-9]+)/, a); printf "%010d %s\n", a[1] ? a[1] : 0, $0}' | sort -n | sed 's/^[0-9]* //' >sort_default.txt

# 分析路径均衡程度
python count_gpu_pairs.py result-default-nvlink-nic8.json

/wzd/syccl/build$ python3 ../scripts/runexp.py "default-nvlink" "syn_res/results-default-nvlink" "1.0"


./build/synthesize  -f ./build/syn_res/results-default-nvlink/default-nvlink-4hosts-8gpu-8nic-pod/ag/configs/1073741824B-prune=small-config.json resim -i build/syn_res/results-default-nvlink/default-nvlink-4hosts-8gpu-8nic-pod/ag/1073741824B-prune=small-result.json  -o default-1GB.json

./build/synthesize  -f ./build/syn_res/results-default-nvlink/default-nvlink-4hosts-8gpu-8nic-pod/ag/configs/67108864B-prune\=small-config.json resim -i build/syn_res/results-default-nvlink/default-nvlink-4hosts-8gpu-8nic-pod/ag/67108864B-prune\=small-result.json -o default-64MB.json