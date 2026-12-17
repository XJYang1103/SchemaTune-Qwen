"""DDP与ZeRO-3共用的参数聚合、Adapter保存和工程测量。"""
from contextlib import contextmanager
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import torch
import torch.distributed as dist
from transformers import TrainerCallback


@contextmanager
def gathered(parameters):
    parameters = list(parameters)
    if any(hasattr(p, 'ds_id') for p in parameters):
        import deepspeed
        with deepspeed.zero.GatheredParameters(parameters):
            yield
    else:
        yield


def adapter_hash(model, adapter=None):
    selected = [(n, p) for n, p in model.named_parameters()
                if ('.' + adapter + '.' in n if adapter else p.requires_grad)]
    digest = hashlib.sha256()
    with gathered(p for _, p in selected):
        for name, p in selected:
            digest.update(name.encode())
            digest.update(p.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def save_adapter(model, directory, adapter='default'):
    selected = [(n, p) for n, p in model.named_parameters() if '.' + adapter + '.' in n]
    with gathered(p for _, p in selected):
        if not dist.is_initialized() or dist.get_rank() == 0:
            state = {n: p.detach().cpu().clone() for n, p in selected}
            model.save_pretrained(directory, selected_adapters=[adapter], state_dict=state,
                                  safe_serialization=True)
    if dist.is_initialized():
        dist.barrier()


def engine_record(trainer):
    engine = trainer.model_wrapped
    if trainer.is_deepspeed_enabled:
        import deepspeed
        assert isinstance(engine, deepspeed.DeepSpeedEngine)
        assert engine.zero_optimization_stage() == 3
        parts = [p for p in engine.module.parameters() if hasattr(p, 'ds_id')]
        assert parts and all(hasattr(p, 'ds_tensor') for p in parts)
        return {'execution_mode': 'deepspeed_zero3', 'zero_stage': 3,
                'partitioned_parameter_count': len(parts),
                'global_parameter_elements': sum(p.ds_numel for p in parts),
                'local_partition_elements': sum(p.ds_tensor.numel() for p in parts),
                'deepspeed_version': deepspeed.__version__}
    if trainer.accelerator.num_processes == 1:
        return {'execution_mode': 'single_gpu', 'zero_stage': None, 'ddp_wrapped': False}
    from torch.nn.parallel import DistributedDataParallel
    assert isinstance(engine, DistributedDataParallel)
    return {'execution_mode': 'two_gpu_ddp', 'zero_stage': None, 'ddp_wrapped': True}


def loss_scale(accelerator, engine):
    if accelerator.scaler is not None:
        return float(accelerator.scaler.get_scale())
    optimizer = getattr(engine, 'optimizer', None)
    return float(getattr(optimizer, 'cur_scale', getattr(optimizer, 'loss_scale', 1.0)))


def disable_zero3_execution_trace_cache(trainer):
    """旧版ZeRO-3遇到生成/参考/训练路径切换时，每次完整前向重建调度轨迹。"""
    import deepspeed
    assert deepspeed.__version__ == '0.17.6', '升级DeepSpeed后重新核对兼容处理'
    engine = trainer.model_wrapped
    assert engine.zero_optimization_stage() == 3
    coordinator = engine.optimizer.parameter_offload.get_param_coordinator()
    resets = {'count': 0}

    def clear_before_forward(module, args):
        # 在DeepSpeed原有reset_step之前作废旧轨迹，避免用不完整记录构造预取队列。
        # 参数聚合、梯度通信和优化器仍由ZeRO-3执行，代价是关闭跨前向轨迹复用。
        if not coordinator.is_invalid_trace():
            coordinator._invalidate_trace()
        resets['count'] += 1

    handle = engine.module.register_forward_pre_hook(clear_before_forward, prepend=True)
    return handle, resets


class EngineeringMonitor(TrainerCallback):
    """两种后端使用同一计时口径；短程停止不改变原正式学习率调度。"""
    def __init__(self, config, target):
        self.config = config
        self.target = Path(target)
        self.trainer = None
        self.steps = []
        self.phases = []
        self.engine = {}
        self.overall_allocated = torch.cuda.max_memory_allocated()
        self.overall_reserved = torch.cuda.max_memory_reserved()
        self.nvml_peak = 0
        self.stop_event = threading.Event()
        self._nvml_thread = None
        self.generated_tokens = 0
        self.generated_responses = 0

    def _sample_nvml(self):
        # 每个rank只统计自己的进程显存；NVML包含PyTorch之外的CUDA分配。
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(int(os.environ['LOCAL_RANK']))
            while not self.stop_event.is_set():
                values = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
                self.nvml_peak = max(self.nvml_peak, *[p.usedGpuMemory for p in values
                                                     if p.pid == os.getpid()], 0)
                self.stop_event.wait(.2)
        except Exception as exc:
            self.nvml_error = str(exc)

    def _collect_peak(self):
        self.overall_allocated = max(self.overall_allocated, torch.cuda.max_memory_allocated())
        self.overall_reserved = max(self.overall_reserved, torch.cuda.max_memory_reserved())

    @contextmanager
    def phase(self, name):
        torch.cuda.synchronize()
        self._collect_peak()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        try:
            yield
        finally:
            torch.cuda.synchronize()
            self.phases.append({'phase': name, 'seconds': time.perf_counter() - start,
                                'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                                'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30})
            self._collect_peak()
            torch.cuda.reset_peak_memory_stats()

    def attach(self, trainer):
        self.trainer = trainer
        original = trainer.model.generate
        @wraps(original)
        def generate(*args, **kwargs):
            with self.phase('generation'):
                output = original(*args, **kwargs)
            sequences = output.sequences if hasattr(output, 'sequences') else output
            prompt = kwargs.get('input_ids', args[0] if args else None)
            tail = sequences[:, prompt.shape[1]:]
            eos = trainer.processing_class.eos_token_id
            for row in tail:
                where = (row == eos).nonzero()
                self.generated_tokens += int(where[0]) + 1 if where.numel() else row.numel()
            self.generated_responses += len(sequences)
            return output
        trainer.model.generate = generate

    def on_train_begin(self, args, state, control, **kwargs):
        self.engine = engine_record(self.trainer)
        if self.trainer.is_deepspeed_enabled and self.config.get('runtime', {}).get('zero3_disable_trace_cache'):
            self.trace_handle, self.trace_resets = disable_zero3_execution_trace_cache(self.trainer)
            self.engine['execution_trace_cache'] = 'disabled_by_project_forward_boundary_hook'
        self.started = time.perf_counter()
        self._nvml_thread = threading.Thread(target=self._sample_nvml, daemon=True)
        self._nvml_thread.start()

    def on_step_begin(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        self.step_started = time.perf_counter()
        self.tokens_before = self.generated_tokens
        self.responses_before = self.generated_responses

    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        skipped = bool(self.trainer.accelerator.optimizer_step_was_skipped)
        row = {'step': state.global_step, 'seconds': time.perf_counter() - self.step_started,
               'generated_tokens': self.generated_tokens - self.tokens_before,
               'generated_responses': self.generated_responses - self.responses_before,
               'optimizer_step_skipped': skipped,
               'loss_scale': loss_scale(self.trainer.accelerator, self.trainer.model_wrapped)}
        self.steps.append(row)
        if skipped:
            raise RuntimeError('FP16优化器跳步，停止当前运行并记录恢复')
        stop = self.config.get('engineering_stop_steps')
        if stop and state.global_step >= stop:
            control.should_training_stop = True

    def finish(self):
        self.stop_event.set()
        if self._nvml_thread:
            self._nvml_thread.join(timeout=1)
        self._collect_peak()
        return {**self.engine, 'trace_cache_reset_count': getattr(self, 'trace_resets', {}).get('count', 0), 'step_measurements': self.steps, 'phase_measurements': self.phases,
                'peak_allocated_gib': self.overall_allocated / 2**30,
                'peak_reserved_gib': self.overall_reserved / 2**30,
                'nvml_process_peak_gib': self.nvml_peak / 2**30 if self.nvml_peak else None,
                'nvml_error': getattr(self, 'nvml_error', None),
                'actual_generated_tokens': self.generated_tokens,
                'actual_generated_responses': self.generated_responses}
