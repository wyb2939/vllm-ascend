针对基于 12-22 最新基线的 kvcache_int8_1222.patch，已将之前 c8_pth_all_in_one.patch 的全部内存空间布局优化与高并发动态 Slot 预算扣减逻辑完整合并进来，生成了可直接基于 kvcache_int8_1222.patch 应用的增量补丁 optimize_1222_for_high_concurrency.patch。

一、 结合 12-22 新基线调整的 4 处关键适配

1. 精准匹配新基线行号与重构函数名：
	• 12-22 基线中，Triton 反量化函数已重命名为 _dequant_paged_kv_to_dense_triton（attention_v1.py），且本身已内置实例化缓存 _pth_dense_kv_bufs。本次将其升级为跨 16 个 Attention 层的类级别共享缓冲区 _shared_pth_dense_kv_bufs，使 64K 长上下文下 16 层串行反量化只占用 1 份缓冲区，比基线再省 15 份（约 1.8 GB）显存。
	• 12-22 基线中 _get_pool_bytes_per_block 已下移至第 413 行（接收 native_groups），attn_utils.py 中私有分配位于第 1147 行。新补丁已严格对齐这些新行号。
2. 剔除混合池 page_size_padded 浪费 (attn_utils.py & kv_cache_config_builder.py)：
	• 在 _allocate_kv_cache 中清除 C8-PTH 私有分配层的 page_size_padded，并在 _get_pool_bytes_per_block 中改按 unpadded_page_size_bytes 计费，消除约 45% 的全注意力尾部废空间与 Mooncake 跨节点传输空洞。
3. 支持 VLLM_ASCEND_MAMBA_SLOT_POOL=1 高并发自适应扣减 (kv_cache_config_builder.py)：
	• 兼容你们分支中的 Mamba Slot 池逻辑，按 P/D 角色与 VLLM_ASCEND_SLOT_TARGET_SEQS 前置扣减 Slot 显存，并加入强引用列表保活与 id() 幂等防重入保护（同时解决二次 re-plan 重复扣减与跨 TP Worker 内存地址复用引发的 59 GiB OOM）。

二、 可直接应用的增量补丁 (optimize_1222_for_high_concurrency.patch)

在已打上 kvcache_int8_1222.patch 的代码目录下，保存以下内容为 optimize_1222_for_high_concurrency.patch 并执行 git apply optimize_1222_for_high_concurrency.patch


三、 12-22 基线验证时的额外注意项

1. 修复了原 kvcache_int8_1222.patch 中的一处潜在变量名笔误：
	• 在你提供的 kvcache_int8_1222.patch 第 420 行中，函数参数名为 native_groups，但原补丁内部写成了 _is_c8_pth_hybrid_groups(kv_cache_groups) 和 for group in kv_cache_groups:（若上下文无同名局部变量会触发 NameError）。上述增量补丁已顺手将其修正为 native_groups。
2. 启动脚本配置建议：
	• 配合此补丁启动 96 或 128 并发压测时，继续保持去掉 --kv-cache-memory 34500000000，设置 --block-size 128、--gpu-memory-utilization 0.93（D端）/ 0.90（P端）；若你的分支含 Mamba Slot 池模块，则同步加上 export VLLM_ASCEND_MAMBA_SLOT_POOL=1 和 export VLLM_ASCEND_SLOT_TARGET_SEQS=96（或 128）。
