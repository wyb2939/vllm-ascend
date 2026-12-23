#!/bin/bash
# 2P1D · P0 节点（prefill）：卡 10,11，TP=2，enforce-eager
# 适配 64K 输入 / 2K 输出
# 用法：bash start_p.sh   （日志写入 results/c4_prefill_p0.log，进程后台运行）
set -u
BASE=/mnt/share/w00544044/c8pd
RESULT=$BASE/results
MODEL=/mnt/share/weight/Qwen3.6-27B-w8a8-1-c8pth
mkdir -p "$RESULT"
# 日志按启动时间戳命名，避免重启覆盖历史日志；同时维护固定软链便于实时查看
LOGFILE="$RESULT/c4_prefill_p0_$(date +%Y%m%d_%H%M%S).log"
ln -sfn "$(basename "$LOGFILE")" "$RESULT/c4_prefill_p0.log"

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
# 各 P/D 必须使用不同 HCCL 端口段（P0=60000-60999, D=61000-61999, P1=62000-62999）
export HCCL_NPU_SOCKET_PORT_RANGE=60000-60999

cd /vllm-workspace/vllm-ascend

ASCEND_RT_VISIBLE_DEVICES=10,11 nohup vllm serve "$MODEL" \
  --host 0.0.0.0 --port 28100 \
  --quantization ascend --kv-cache-dtype bfloat16 \
  --mamba-ssm-cache-dtype bfloat16 \
  --tensor-parallel-size 2 \
  --max-model-len 67584 --max-num-batched-tokens 16384 --max-num-seqs 96 \
  --gpu-memory-utilization 0.90 \
  --trust-remote-code --enforce-eager \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --long-prefill-token-threshold 4096 \
  --long-prefill-token-threshold-adaptive \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --kv-transfer-config '{"kv_connector":"MooncakeHybridConnector","kv_role":"kv_producer","kv_port":41000,"engine_id":"0","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":2},"decode":{"dp_size":1,"tp_size":2}}}' \
  > "$LOGFILE" 2>&1 &
echo $! > "$RESULT/c4_prefill_p0.pid"
echo "P0 started pid=$(cat "$RESULT/c4_prefill_p0.pid") log=$LOGFILE"
