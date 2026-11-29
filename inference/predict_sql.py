"""使用本地 Qwen 基座或指定 LoRA Adapter 逐条生成 SQL，不向模型提供参考答案。"""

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
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/base_inference.json")
    parser.add_argument("--limit", type=int, default=0, help="取前 N 条做试跑；0 表示全部")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit 不能为负数")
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
    if not selected:
        raise ValueError("没有可推理的样本")
    set_seed(config["seed"])
    print(f"物理 GPU {config['gpu_index']}：{torch.cuda.get_device_name(0)}；样本数 {len(selected)}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(config["model_path"], local_files_only=True)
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
        eos_token_id=model.generation_config.eos_token_id,
        bos_token_id=model.generation_config.bos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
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
    with (args.output_dir / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        
        for index, row in enumerate(selected, 1):
            messages = build_messages(row)
            inputs = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt",
            ).to(model.device)
            input_length = inputs["input_ids"].shape[1]
            sample_started = time.perf_counter()
            with torch.inference_mode():
                # 禁止 Transformers 用模型默认采样设置覆盖贪心配置。
                generated = model.generate(
                    **inputs, generation_config=generation_config,
                    use_model_defaults=config["use_model_defaults"],
                    do_sample=config["do_sample"],
                )
            # 因果语言模型的输出包含原输入，只解码新生成的部分。
            new_ids = generated[0, input_length:]
            prediction = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            eos = generation_config.eos_token_id
            eos_ids = eos if isinstance(eos, list) else [eos]
            ended = len(new_ids) > 0 and int(new_ids[-1]) in eos_ids
            result = {
                "id": row["id"], "db_id": row["db_id"], "prediction": prediction,
                "input_tokens": input_length, "generated_tokens": len(new_ids),
                "finish_reason": "eos" if ended else "length",
                "generation_seconds": round(time.perf_counter() - sample_started, 3),
            }
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"[{index}/{len(selected)}] {row['id']}：{prediction}", flush=True)
    metadata["generation_seconds"] = round(time.perf_counter() - generation_started, 3)
    metadata["peak_gpu_memory_gib"] = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
    metadata["completed"] = True
    (args.output_dir / "run_config.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("预测已保存：", args.output_dir / "predictions.jsonl", flush=True)


if __name__ == "__main__":
    main()
