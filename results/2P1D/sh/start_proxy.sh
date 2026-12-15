#!/bin/bash
# 2P1D · PD 负载均衡 proxy（端口 28001）
# 客户端只连 proxy，由 proxy 把 prefill 请求轮流发 P0(28100)/P1(28110)、decode 请求发 D(28200)
set -u
BASE=/mnt/share/w00544044/c8pd
RESULT=$BASE/results
mkdir -p "$RESULT"
cd /vllm-workspace/vllm-ascend

nohup python3 examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
  --port 28001 --host 0.0.0.0 \
  --prefiller-hosts 127.0.0.1 127.0.0.1 --prefiller-ports 28100 28110 \
  --decoder-hosts 127.0.0.1 --decoder-ports 28200 \
  > "$RESULT/c4_proxy.log" 2>&1 &
echo $! > "$RESULT/c4_proxy.pid"
echo "proxy started pid=$(cat "$RESULT/c4_proxy.pid") log=$RESULT/c4_proxy.log"
