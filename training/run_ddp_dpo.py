"""双进程DDP或ZeRO-3的SQL偏好训练：同基座双Adapter，冻结参考在线计算。"""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(path):
    started = time.perf_counter()
    c = yaml.safe_load(path.read_text())
    import torch
    import torch.distributed as dist
    from accelerate import Accelerator
    from accelerate.utils import GradScalerKwargs
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
    from trl import DPOConfig, DPOTrainer
    from training.distributed_training_support import gathered, adapter_hash, save_adapter, EngineeringMonitor, engine_record

    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    world = int(os.environ.get('WORLD_SIZE', '1'))
    assert world == 2, '此入口只用于torchrun双卡DDP'
    torch.cuda.set_device(local_rank)
    original_init = Accelerator.__init__

    def initialize(self, *args, **kwargs):
        kwargs['kwargs_handlers'] = [*kwargs.get('kwargs_handlers', []),
            GradScalerKwargs(init_scale=float(c.get('fp16_initial_scale', 8192.0)))]
        original_init(self, *args, **kwargs)

    Accelerator.__init__ = initialize
    args_dict = dict(c['training_args'])
    using_deepspeed = bool(args_dict.get('deepspeed'))
    output = Path(args_dict['output_dir'])
    target = output.parent
    assert not (output / 'adapter_model.safetensors').exists(), '禁止覆盖已有正式权重'
    set_seed(int(args_dict.get('seed', 42)))
    train_path = Path(c['train_file'])
    if c.get('manifest_file'):
        manifest = json.loads(Path(c['manifest_file']).read_text())
        assert sha(train_path) == manifest['files_sha256'][train_path.name]
    tokenizer = AutoTokenizer.from_pretrained(c['model_path'], local_files_only=True)
    tokenizer.padding_side = 'right'
    assert tokenizer.eos_token_id == 151645
    raw = json.loads(train_path.read_text())
    assert len(raw) == int(c.get('expected_training_pairs', 118))
    encoded = []
    maximum_length = 0
    for row in raw:
        assert isinstance(row['chosen'], str) and isinstance(row['rejected'], str)
        messages = []
        if row.get('system'):
            messages.append({'role': 'system', 'content': row['system']})
        question = row['instruction'] + ('\n' + row['input'] if row.get('input') else '')
        messages.append({'role': 'user', 'content': question})
        prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        chosen = tokenizer.encode(row['chosen'], add_special_tokens=False) + [tokenizer.eos_token_id]
        rejected = tokenizer.encode(row['rejected'], add_special_tokens=False) + [tokenizer.eos_token_id]
        maximum_length = max(maximum_length, len(prompt) + max(len(chosen), len(rejected)))
        assert len(prompt) + max(len(chosen), len(rejected)) <= 3072, '禁止静默截断完整问题/答案'
        encoded.append({'prompt_input_ids': prompt, 'chosen_input_ids': chosen,
                        'rejected_input_ids': rejected})

    args_dict.update(model_adapter_name='default', ref_adapter_name='reference',
        precompute_ref_log_probs=False, reference_free=False, max_length=3072,
        use_logits_to_keep=True,
        max_prompt_length=None, max_completion_length=None, remove_unused_columns=False,
        ddp_find_unused_parameters=False, loss_type='sigmoid', beta=float(c.get('beta', 0.1)),
        fp16=True, bf16=False, gradient_checkpointing_kwargs={'use_reentrant': using_deepspeed},
        save_strategy='no', logging_steps=1, report_to=[], eval_strategy='no')
    training_args = DPOConfig(**args_dict)
    model = AutoModelForCausalLM.from_pretrained(c['model_path'], dtype=torch.float16,
        device_map=None if using_deepspeed else {'': local_rank}, attn_implementation='eager', local_files_only=True)
    model = PeftModel.from_pretrained(model, c['starting_adapter'], adapter_name='default',
                                    is_trainable=True, autocast_adapter_dtype=True)
    # PEFT 0.17.1二次load_adapter默认先建FP16层、复制检查点后才升FP32，
    # 会不可逆舍入原FP32 SFT权重。先创建参考层并升FP32，再加载同一检查点。
    reference_config = deepcopy(model.peft_config['default'])
    reference_config.inference_mode = True
    model.add_adapter('reference', reference_config)
    for name, parameter in model.named_parameters():
        if '.reference.' in name:
            parameter.data = parameter.data.to(torch.float32)
    model.load_adapter(c['starting_adapter'], adapter_name='reference', is_trainable=False,
                       autocast_adapter_dtype=True)
    model.set_adapter('default')
    model.config.use_cache = False
    model.enable_input_require_grads()
    assert all('.default.' in name for name, p in model.named_parameters() if p.requires_grad)
    assert all(not p.requires_grad for name, p in model.named_parameters() if '.reference.' in name)
    parameters = dict(model.named_parameters())
    for name, parameter in parameters.items():
        if '.default.' in name:
            reference_parameter = parameters[name.replace('.default.', '.reference.')]
            assert parameter.dtype == reference_parameter.dtype == torch.float32
            assert torch.equal(parameter, reference_parameter), '初始policy/reference权重必须逐元素一致'

    def parameter_hash(adapter):
        return adapter_hash(model, adapter)

    reference_before = parameter_hash('reference')
    reference_before_loaded = reference_before
    initial_logp_difference = None
    probe = torch.tensor([encoded[0]['prompt_input_ids']], device=f'cuda:{local_rank}')
    model.eval()
    with torch.no_grad(), gathered(model.parameters()):
        policy_logits = model(input_ids=probe, logits_to_keep=1, use_cache=False).logits.float()
        model.set_adapter('reference')
        reference_logits = model(input_ids=probe, logits_to_keep=1, use_cache=False).logits.float()
    difference = float((policy_logits - reference_logits).abs().max())
    assert difference < 0.002, difference
    model.set_adapter('default')
    del probe, policy_logits, reference_logits

    class SQLDPOTrainer(DPOTrainer):
        def _prepare_dataset(self, dataset, processing_class, args, dataset_name):
            # 原生模板已编码并核对长度，禁止再次分词/自动截断。
            assert {'prompt_input_ids', 'chosen_input_ids', 'rejected_input_ids'} <= set(dataset.column_names)
            return dataset

        @contextmanager
        def null_ref_context(self):
            # 引用同一个基座上的冻结SFT Adapter，绝不退回无SFT的原始Qwen。
            actual = self.accelerator.unwrap_model(self.model)
            actual.set_adapter('reference')
            try:
                yield
            finally:
                actual.set_adapter('default')

    logs, updates, holder = [], [], {}

    class Monitor(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            nonlocal reference_before, initial_logp_difference
            current = holder['trainer']
            # ZeRO-3 FP16引擎会转换模型权重，以转换后的冻结参考为训练期核验起点。
            reference_before = parameter_hash('reference')
            batch = current.data_collator([encoded[0]])
            batch = {k: v.to(current.accelerator.device) if torch.is_tensor(v) else v
                     for k, v in batch.items()}
            current.model_wrapped.eval()
            with torch.no_grad():
                policy = current.concatenated_forward(current.model_wrapped, batch)
                chosen, rejected = current.compute_ref_log_probs(batch)
            initial_logp_difference = max(float((policy['chosen_logps'] - chosen).abs().max()),
                                          float((policy['rejected_logps'] - rejected).abs().max()))
            assert initial_logp_difference < 1e-4, initial_logp_difference
            current.model_wrapped.train()

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                if any(key in logs and not math.isfinite(float(logs[key])) for key in ['loss', 'grad_norm']):
                    raise RuntimeError('DPO数值出现非有限值')
                entry = {'step': state.global_step, **logs}
                globals_logs.append(entry)
                if rank == 0:
                    write(target / 'progress.json', {'step': state.global_step, 'max_steps': state.max_steps,
                                                   'world_size': world, 'last_log': entry})

        def on_step_end(self, args, state, control, **kwargs):
            accelerator = holder['trainer'].accelerator
            skipped = bool(accelerator.optimizer_step_was_skipped)
            updates.append({'step': state.global_step, 'optimizer_step_skipped': skipped})
            if skipped:
                raise RuntimeError('FP16优化器跳步，交由协调器恢复')

    globals_logs = logs
    engineering = EngineeringMonitor(c, target)
    trainer = SQLDPOTrainer(model=model, ref_model=None, args=training_args,
        train_dataset=Dataset.from_list(encoded), processing_class=tokenizer, callbacks=[Monitor(), engineering])
    engineering.attach(trainer)
    holder['trainer'] = trainer
    assert trainer.ref_model is None and trainer.ref_adapter_name == 'reference'
    assert trainer.accelerator.num_processes == 2
    train_result = trainer.train()
    assert parameter_hash('reference') == reference_before, '冻结参考权重发生变化'
    assert all(not p.requires_grad for name, p in model.named_parameters() if '.reference.' in name)
    actual_engine = engine_record(trainer)
    with engineering.phase('saving'):
        save_adapter(model, output)
    measurements = engineering.finish()
    local = {'rank': rank, 'local_rank': local_rank, **actual_engine,
        'backend': dist.get_backend(), 'trainable_parameters_sha256': parameter_hash('default'),
        'reference_sha256_loaded_fp32': reference_before_loaded,
        'reference_sha256_before': reference_before, 'reference_sha256_after': parameter_hash('reference'),
        **measurements,
        'optimizer_updates': updates}
    distributed = [None] * world
    dist.all_gather_object(distributed, local)
    assert len({r['trainable_parameters_sha256'] for r in distributed}) == 1, 'DDP参数不同步'
    if rank == 0:
        # default命名Adapter可直接保存到根目录，避免额外policy子目录影响统一推理入口。
        model.set_adapter('default')
        trainer.save_state()
        assert (output / 'adapter_model.safetensors').exists()
        write(target / 'training_profile.json', {'status': 'completed',
            'global_step': trainer.state.global_step, 'training_pairs': len(encoded), 'world_size': world,
            'micro_batch': trainer.args.per_device_train_batch_size,
            'gradient_accumulation': trainer.args.gradient_accumulation_steps,
            'global_effective_pair_batch': trainer.args.per_device_train_batch_size * trainer.args.gradient_accumulation_steps * world,
            'elapsed_seconds': time.perf_counter() - started, 'train_metrics': train_result.metrics,
            'peak_allocated_gib': local['peak_allocated_gib'], 'distributed_records': distributed,
            'optimizer_updates': updates, 'logs': logs, 'data_sha256': sha(train_path),
            'initial_policy_reference_max_logit_difference': difference, 'maximum_sequence_length': maximum_length,
            'initial_adapter_weights_exactly_equal': True,
            'initial_actual_batch_policy_reference_max_logp_difference': initial_logp_difference,
            'lora_compute_dtype': str(next(p.dtype for n,p in model.named_parameters() if '.default.' in n)),
            'execution_mode': actual_engine['execution_mode'],
            'engineering': measurements,
            'starting_adapter': c['starting_adapter'], 'config_sha256': sha(path)})
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(12, 3))
        for ax, key in zip(axes, ['loss', 'grad_norm', 'rewards/margins']):
            points = [r for r in logs if key in r]
            ax.plot([r['step'] for r in points], [r[key] for r in points])
            ax.set(xlabel='Optimizer step', ylabel=key)
        report = Path(c.get('report_dir', target))
        report.mkdir(parents=True, exist_ok=True)
        fig.tight_layout();fig.savefig(report / 'training_curves.png');plt.close(fig)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    run(parser.parse_args().config)
