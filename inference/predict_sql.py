"""统一的模型推理脚本：让原模型或加载 Adapter 的模型回答一批题，生成 SQL，保存给评价程序打分。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time


import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

def build_messages(row):
    # 仅使用任务要求和问题输入，不读取 output 字段。
    return [
        {"role": "system", "content": row["instruction"]},
        {"role": "user", "content": row["input"]},
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # 默认使用已冻结DPO；原模型对照显式指定configs/base_inference.json。
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/release/final_dpo/inference.json")
    parser.add_argument("--limit", type=int, default=0, help="取前 N 条做试跑；0 表示全部")
    parser.add_argument("--num-shards", type=int, default=1, help="按原始行下标拆成互斥推理分片")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit 不能为负数")
    if args.num_shards<1 or not 0<=args.shard_index<args.num_shards:
        parser.error("分片编号必须在分片数量范围内")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    # 必须在导入 torch 前指定物理 GPU；进程内 cuda:0 对应这里的 GPU 1。
    os.environ["CUDA_VISIBLE_DEVICES"] = str(config["gpu_index"])
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请检查 GPU 驱动与访问权限")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("输出目录非空，请为本次运行指定新目录")
    data_path = Path(config["data_file"])
    rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = rows[:args.limit] if args.limit else rows
    selected = selected[args.shard_index::args.num_shards]
    if not selected:
        raise ValueError("没有可推理的样本")
    set_seed(config["seed"])
    print(f"物理 GPU {config['gpu_index']}：{torch.cuda.get_device_name(0)}；样本数 {len(selected)}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(config["model_path"], local_files_only=True)
    tokenizer.padding_side = "left"
    started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        config["model_path"],
        dtype=getattr(torch, config["dtype"]),
        device_map={"": 0},
        low_cpu_mem_usage=True,
        attn_implementation=config["attn_implementation"],
        local_files_only=True,
    )
    if config.get("adapter_path"):
        from peft import PeftModel
        # 基座先以 FP16 加载，再挂载指定 Adapter，复用相同推理流程。
        model = PeftModel.from_pretrained(model, config["adapter_path"], autocast_adapter_dtype=False)
        print("已加载 Adapter：", config["adapter_path"], flush=True)
    model.eval()
    print(f"模型加载完成：{time.perf_counter() - started:.1f} 秒；精度 {model.dtype}", flush=True)
    generation_config = GenerationConfig(
        max_new_tokens=config["max_new_tokens"],
        do_sample=config["do_sample"],
        eos_token_id=config.get("eos_token_id_override", model.generation_config.eos_token_id),
        bos_token_id=model.generation_config.bos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    # 仅采样任务读取这些参数，既有贪心评价配置保持原行为。
    if config["do_sample"]:
        generation_config.temperature = float(config.get("temperature", 1.0))
        generation_config.top_p = float(config.get("top_p", 1.0))
        generation_config.top_k = int(config.get("top_k", 50))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # 保存同一批参考样本给评价端，模型生成时不使用其中的 output。
    with (args.output_dir / "evaluation_gold.jsonl").open("w", encoding="utf-8") as stream:
        for row in selected:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    model_source_path = Path(config["model_path"]) / "model-source.json"
    metadata = {
        "config": config,
        "run_kind": config.get("run_kind", "model_smoke" if len(selected) < len(rows) else "base_model_full_split"),
        "selection": "first_n" if args.limit else "all",
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "sample_count": len(selected),
        "source_sample_count": len(rows),
        "input_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "model_source": json.loads(model_source_path.read_text()) if model_source_path.exists() else None,
        "chat_roles": {"system": "instruction", "user": "input"},
        "generation_config": generation_config.to_dict(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    generation_started = time.perf_counter()
    batch_size = int(config.get("batch_size", 1))
    if batch_size < 1:
        raise ValueError("batch_size 必须大于0")
    metadata["requested_batch_size"] = batch_size
    metadata["actual_batch_sizes"] = []
    metadata["batch_size_changes"] = []
    index = 0
    with (args.output_dir / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        while index < len(selected):
            batch = selected[index:index + batch_size]
            texts = [tokenizer.apply_chat_template(build_messages(row), tokenize=False, add_generation_prompt=True) for row in batch]
            inputs = tokenizer(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
            input_width = inputs["input_ids"].shape[1]
            sample_started = time.perf_counter()
            generated = None
            try:
                with torch.inference_mode():
                    generated = model.generate(
                        **inputs, generation_config=generation_config,
                        use_model_defaults=config["use_model_defaults"],
                        do_sample=config["do_sample"],
                    )
            except torch.cuda.OutOfMemoryError:
                if batch_size == 1:
                    raise
                metadata["batch_size_changes"].append({"after_samples": index, "from": batch_size, "to": max(1, batch_size // 2), "reason": "oom"})
                batch_size = max(1, batch_size // 2)
            if generated is None:
                # 异常栈退出后释放临时张量，再降低batch重试，未完成的题不会写出。
                import gc
                del inputs
                gc.collect()
                torch.cuda.empty_cache()
                print(f"显存不足，降低推理batch到{batch_size}重试", flush=True)
                continue
            elapsed = time.perf_counter() - sample_started
            metadata["actual_batch_sizes"].append(len(batch))
            eos = generation_config.eos_token_id
            eos_ids = eos if isinstance(eos, list) else [eos]
            for offset, row in enumerate(batch):
                # 左侧padding后统一从输入矩阵宽度切出答案，不能按单题有效长度切。
                tokens = generated[offset, input_width:].tolist()
                eos_position = next((i for i, token in enumerate(tokens) if token in eos_ids), None)
                if eos_position is not None:
                    tokens = tokens[:eos_position + 1]
                prediction = tokenizer.decode(tokens, skip_special_tokens=True).strip()
                result = {
                    "id": row["id"], "db_id": row["db_id"], "prediction": prediction,
                    "input_tokens": int(inputs["attention_mask"][offset].sum()), "generated_tokens": len(tokens),
                    "finish_reason": "eos" if eos_position is not None else "length",
                    "batch_size_actual": len(batch), "batch_generation_seconds": round(elapsed, 3),
                    "generation_seconds": round(elapsed / len(batch), 3),
                }
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            index += len(batch)
            print(f"已生成 {index}/{len(selected)}，batch={len(batch)}", flush=True)
            del inputs, generated
    metadata["generation_seconds"] = round(time.perf_counter() - generation_started, 3)
    metadata["peak_gpu_memory_gib"] = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
    metadata["completed"] = True
    (args.output_dir / "run_config.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("预测已保存：", args.output_dir / "predictions.jsonl", flush=True)


if __name__ == "__main__":
    main()
