#!/bin/bash
# 1P1D · 固定数据集性能测试（64K 输入 / 2K 输出）
# 用法：bash start_bench.sh [并发数] [请求条数]
#   并发数   默认 20，映射到 --batch-size
#   请求条数 默认 256（= 固定数据集全部条数），映射到 --num-prompts
#
# 数据集、模型、服务地址等均在 cfg_fixed.py 中定义，本脚本不做重复配置。
# 数据一致性保证：
#   - cfg_fixed.py 指向预生成的固定数据集，内容不随运行变化；
#   - 每次运行都取该文件的前 N 条（N = 请求条数），不同并发下请求内容完全相同；
#   - 并发只影响 --batch-size，不影响发送的数据本身。
set -u

CONCURRENCY="${1:-20}"
NUM_PROMPTS="${2:-256}"

BASE=/mnt/share/w00544044/c8pd
CFG=$BASE/cfg_fixed.py
WORK_DIR=$BASE/results/fixed_c${CONCURRENCY}

mkdir -p "$WORK_DIR"

echo "===== fixed bench: concurrency=${CONCURRENCY}, num_prompts=${NUM_PROMPTS} ====="
echo "cfg     : $CFG"
echo "work_dir: $WORK_DIR"

ais_bench "$CFG" \
  --mode perf \
  --batch-size "$CONCURRENCY" \
  --num-prompts "$NUM_PROMPTS" \
  --num-warmups 4 \
  -w "$WORK_DIR" \
  -y
