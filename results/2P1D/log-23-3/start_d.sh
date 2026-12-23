#!/bin/bash
# 2P1D · D 节点（decode）：卡 14,15，TP=2，FULL_DECODE_ONLY 图模式
# 适配 64K 输入 / 2K 输出。注意：必须保持 --enable-prefix-caching（hybrid 模型 + Mooncake Mamba state 依赖）
# 用法：bash start_d.sh   （必须在 P0/P1 监听后再启动）
set -u
BASE=/mnt/share/w00544044/c8pd
RESULT=$BASE/results
MODEL=/mnt/share/weight/Qwen3.6-27B-w8a8-1-c8pth
mkdir -p "$RESULT"
LOGFILE="$RESULT/c4_decode_$(date +%Y%m%d_%H%M%S).log"
ln -sfn "$(basename "$LOGFILE")" "$RESULT/c4_decode.log"

export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.3.0.P250/opp/vendors/custom_transformer/op_api/lib/:/usr/local/python3.12.13/lib/python3.12/site-packages/mooncake:${LD_LIBRARY_PATH}
export PYTORCH_NPU_ALLOC_CONF=max_split_size_mb:256
export VLLM_HOST_IP=80.5.17.102
export HCCL_IF_IP=80.5.17.102
export GLOO_SOCKET_IFNAME=enp48s3u1u1
export TP_SOCKET_IFNAME=enp48s3u1u1
export HCCL_SOCKET_IFNAME=enp48s3u1u1
export HCCL_EXEC_TIMEOUT=204
export HCCL_CONNECT_TIMEOUT=120
export VLLM_MOONCAKE_CONNECTOR_TIMEOUT=1800
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
# D 使用与 P 不同的 HCCL 端口段
export HCCL_NPU_SOCKET_PORT_RANGE=61000-61999

cd /vllm-workspace/vllm-ascend

ASCEND_RT_VISIBLE_DEVICES=14,15 nohup vllm serve "$MODEL" \
  --host 0.0.0.0 --port 28200 \
  --quantization ascend --kv-cache-dtype bfloat16 \
  --mamba-ssm-cache-dtype bfloat16 \
  --tensor-parallel-size 2 \
  --max-model-len 67584 --max-num-batched-tokens 8192 --max-num-seqs 96 \
  --gpu-memory-utilization 0.80 \
  --trust-remote-code \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [4, 8, 16, 32, 64, 96, 128, 192, 256, 320, 384]}' \
  --enable-prefix-caching \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --kv-transfer-config '{"kv_connector":"MooncakeHybridConnector","kv_role":"kv_consumer","kv_port":41100,"engine_id":"1","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":2},"decode":{"dp_size":1,"tp_size":2}}}' \
  > "$LOGFILE" 2>&1 &
echo $! > "$RESULT/c4_decode.pid"
echo "D started pid=$(cat "$RESULT/c4_decode.pid") log=$LOGFILE"
