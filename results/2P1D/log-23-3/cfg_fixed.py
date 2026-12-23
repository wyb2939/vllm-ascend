# 1P1D · 固定数据集性能测试（ais_bench perf 模式）
# 关键：使用预生成的固定数据集文件，所有并发下发送的请求内容完全一致。
# 数据集：256 条，每条输入 65536 token，输出 2048 token（64K in / 2K out）。
# 并发数由 CLI --batch-size 覆盖；取多少条由 CLI --num-prompts 覆盖。
from mmengine.config import read_base
from ais_bench.benchmark.partitioners import NaivePartitioner
from ais_bench.benchmark.runners.local import LocalRunner
from ais_bench.benchmark.tasks import OpenICLApiInferTask
from ais_bench.benchmark.openicl.icl_prompt_template import PromptTemplate
from ais_bench.benchmark.openicl.icl_retriever import ZeroRetriever
from ais_bench.benchmark.openicl.icl_inferencer import GenInferencer
from ais_bench.benchmark.datasets import CustomDataset
from ais_bench.benchmark.openicl.icl_evaluator import AccEvaluator

with read_base():
    from ais_bench.benchmark.configs.summarizers.perf.default_perf import summarizer

DATASET = "/mnt/share/w00544044/c8pd/dataset_64k_2k_prefix95.jsonl"
MODEL = "/mnt/share/weight/Qwen3.6-27B-w8a8-1-c8pth"

datasets = [
    dict(
        abbr="fixed_64k_2k",
        type=CustomDataset,
        path=DATASET,
        reader_cfg=dict(
            # 不写 test_range，交给 CLI --num-prompts 控制，保证各并发取同一前缀
            input_columns=["question", "max_out_len"],
            output_column="answer",
        ),
        infer_cfg=dict(
            prompt_template=dict(type=PromptTemplate, template="{question}"),
            retriever=dict(type=ZeroRetriever),
            inferencer=dict(type=GenInferencer),
        ),
        eval_cfg=dict(evaluator=dict(type=AccEvaluator), pred_role="BOT"),
        meta_path="",
    )
]

models = [
    dict(
        attr="service",
        type="ais_bench.benchmark.models.VLLMCustomAPI",
        abbr="vllm-api-stream",
        path=MODEL,
        model="",
        stream=True,
        request_rate=0,                 # 0 = 一次性并发打满
        use_timestamp=False,
        retry=2,
        api_key="",
        host_ip="127.0.0.1",
        host_port=28001,                # 连 proxy
        url="",
        max_out_len=2048,
        batch_size=1,                   # 占位，实际由 CLI --batch-size 覆盖
        trust_remote_code=True,
        generation_kwargs=dict(temperature=0.0, ignore_eos=True),
    )
]

infer = dict(
    partitioner=dict(type=NaivePartitioner),
    runner=dict(type=LocalRunner, task=dict(type=OpenICLApiInferTask)),
)
