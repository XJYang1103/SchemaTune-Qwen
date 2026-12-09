"""SQL任务的监督锚GRPO与GAPO-HDI：复用固定版本TRL的采样和优化流程。"""
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from trl import GRPOTrainer

# GAPO-HDI按论文2510.21830v1式5及作者Apache-2.0实现独立迁移。
# 原作者仓库TsingZ0/verl-GAPO，固定提交83fd2b2bad20ee271b8f6b2a39b8a0c7b101e473。
# https://github.com/TsingZ0/verl-GAPO/blob/83fd2b2bad20ee271b8f6b2a39b8a0c7b101e473/verl/trainer/ppo/core_algos.py
# https://github.com/TsingZ0/verl-GAPO/blob/83fd2b2bad20ee271b8f6b2a39b8a0c7b101e473/verl/trainer/ppo/rollout_utils.py
# 这里是HDI版本，不是最高SNR版本，也不是2026年同缩写的自适应剪裁算法。


def hdi_advantages(rewards, group_size=4, tau=0.5, epsilon=1e-4):
    """对每组取最窄覆盖区间的中位数Q，并使用围绕Q计算的尺度。"""
    if rewards.ndim != 1 or rewards.numel() % group_size or group_size < 2:
        raise ValueError('奖励必须是一维完整问题组')
    if not 0 < tau <= 1 or not torch.isfinite(rewards).all():
        raise ValueError('HDI比例或奖励不合法')
    result = torch.empty_like(rewards)
    diagnostics = []
    width = math.ceil(group_size * tau)
    for start in range(0, rewards.numel(), group_size):
        values = rewards[start:start + group_size]
        ordered = sorted(float(v) for v in values.detach().cpu().tolist())
        # 并列时保留先遇到的窗口，与作者实现的严格小于判断一致。
        left = min(range(group_size - width + 1), key=lambda j: ordered[j + width - 1] - ordered[j])
        interval = ordered[left:left + width]
        middle = width // 2
        q = interval[middle] if width % 2 else (interval[middle - 1] + interval[middle]) / 2
        q_tensor = values.new_tensor(q)
        scale = ((values - q_tensor).square().sum() / (group_size - 1)).sqrt()
        result[start:start + group_size] = (values - q_tensor) / (scale + epsilon)
        diagnostics.append({'q': q, 'scale_about_q': float(scale), 'hdi': interval,
                            'raw_rewards': values.detach().cpu().tolist(),
                            'advantages': result[start:start + group_size].detach().cpu().tolist()})
    return result, diagnostics


def build_gold_batch(prompt_ids, prompt_mask, references, tokenizer, cache, length_limit=3072):
    """参考答案只附加到监督分支；学生在线生成仍只读取原始prompt。"""
    if len(references) != prompt_ids.shape[0] or prompt_mask.shape != prompt_ids.shape:
        raise ValueError('监督参考与提示词批量不一致')
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id
    if not isinstance(eos, int) or pad is None:
        raise ValueError('必须设置单个EOS与PAD')
    encoded = []
    for i, sql in enumerate(references):
        if not isinstance(sql, str) or not sql.strip():
            raise ValueError('监督参考SQL缺失')
        if sql not in cache:
            ids = tokenizer.encode(sql, add_special_tokens=False)
            if not ids or ids[-1] != eos:
                ids = [*ids, eos]
            cache[sql] = ids
        ids = cache[sql]
        if int(prompt_mask[i].sum()) + len(ids) > length_limit:
            raise ValueError('完整提示词加参考SQL超过监督长度限制；禁止静默截断')
        encoded.append(ids)
    maximum = max(map(len, encoded))
    gold_ids = prompt_ids.new_full((len(encoded), maximum), pad)
    gold_mask = prompt_mask.new_zeros((len(encoded), maximum))
    for i, ids in enumerate(encoded):
        gold_ids[i, :len(ids)] = torch.tensor(ids, device=prompt_ids.device, dtype=prompt_ids.dtype)
        gold_mask[i, :len(ids)] = 1
    return gold_ids, gold_mask


def masked_gold_cross_entropy(logits, gold_ids, gold_mask):
    """调用方保留G+1个尾部logits，首个位置预测第一个参考token。"""
    if logits.shape[:2] != (gold_ids.shape[0], gold_ids.shape[1] + 1):
        raise ValueError('监督logits未按下一token对齐')
    losses = F.cross_entropy(logits[:, :-1, :].float().transpose(1, 2), gold_ids, reduction='none')
    return (losses * gold_mask).sum() / gold_mask.sum().clamp_min(1)


def make_trainer_class(algorithm, reward_callback, supervised_weight=0.1, advantage_trace_path=None):
    """返回单GPU、每题四答的TRL子类；不修改安装目录或复用验证答案。"""
    aliases = {'grpo_anchor': 'grpo_anchor', 'anchored_grpo': 'grpo_anchor',
               'gapo_hdi': 'gapo_hdi', 'gapo': 'gapo_hdi'}
    if algorithm not in aliases or not math.isfinite(supervised_weight) or supervised_weight < 0:
        raise ValueError('算法或监督权重不合法')
    mode_name = aliases[algorithm]
    trace_path = Path(advantage_trace_path) if advantage_trace_path else None

    class SQLPolicyTrainer(GRPOTrainer):
        def supervision_stats(self):
            totals = getattr(self, '_sql_supervision_totals', {})
            tokens = totals.get('tokens', 0)
            mean = totals.get('nll_token_sum', 0.0) / tokens if tokens else 0.0
            return {'forward_calls': totals.get('calls', 0),
                    'forwarded_sequences': totals.get('sequences', 0),
                    'supervised_tokens': tokens, 'mean_nll': mean,
                    'weighted_mean_nll': supervised_weight * mean,
                    'supervised_weight': supervised_weight if mode_name == 'grpo_anchor' else 0.0}

        def _generate_and_score_completions(self, inputs):
            if self.accelerator.num_processes != 1 or self.num_generations != 4:
                raise ValueError('本轮扩展仅支持单进程GPU和每题四回答')
            output = super()._generate_and_score_completions(inputs)
            if mode_name == 'grpo_anchor':
                cache = getattr(self, '_sql_gold_token_cache', None)
                if cache is None:
                    cache = self._sql_gold_token_cache = {}
                gold_ids, gold_mask = build_gold_batch(
                    output['prompt_ids'], output['prompt_mask'], [r['reference_sql'] for r in inputs],
                    self.processing_class, cache)
                # 这些张量跟随TRL的批量打乱与微批切分，不能按ID临时回查错位。
                output['sql_gold_ids'] = gold_ids
                output['sql_gold_mask'] = gold_mask
                return output
            details = getattr(reward_callback, 'last_batch_details', None)
            if details is None or len(details) != len(inputs):
                raise ValueError('GAPO必须取得当前同批原始奖励记录')
            if len(self.reward_funcs) != 1 or self.reward_weights.numel() != 1 or float(self.reward_weights[0]) != 1.0:
                raise ValueError('本轮GAPO要求单个未加权奖励函数')
            for i, detail in enumerate(details):
                if detail['id'] != inputs[i]['id']:
                    raise ValueError('GAPO奖励与问题顺序错位')
            for i in range(0, len(inputs), 4):
                if len({r['id'] for r in inputs[i:i + 4]}) != 1:
                    raise ValueError('GAPO问题组不完整或已被打乱')
            raw = output['advantages'].new_tensor([r['reward'] for r in details])
            original = output['advantages'].detach().cpu().tolist()
            advantages, groups = hdi_advantages(raw)
            output['advantages'] = advantages
            # GAPO优势不应再次减均值，否则会抵消自适应Q的作用。
            recorded = self._logs.get('advantages')
            if recorded is not None:
                if isinstance(recorded, list):
                    recorded[-len(inputs):] = advantages.detach().cpu().tolist()
                else:
                    for _ in range(min(len(inputs), len(recorded))):
                        recorded.pop()
                    recorded.extend(advantages.detach().cpu().tolist())
            if trace_path:
                trace_path.parent.mkdir(parents=True, exist_ok=True)
                with trace_path.open('a') as stream:
                    for j, group in enumerate(groups):
                        stream.write(json.dumps({'algorithm': 'gapo_hdi_v1', 'id': inputs[j * 4]['id'],
                            'tau': 0.5, 'epsilon': 1e-4, 'original_grpo_advantages': original[j * 4:j * 4 + 4],
                            **group}, ensure_ascii=False) + '\n')
            return output

        def _compute_loss(self, model, inputs):
            loss = super()._compute_loss(model, inputs)
            if mode_name != 'grpo_anchor':
                return loss
            gold_ids, gold_mask = inputs['sql_gold_ids'], inputs['sql_gold_mask']
            input_ids = torch.cat([inputs['prompt_ids'], gold_ids], dim=1)
            attention_mask = torch.cat([inputs['prompt_mask'], gold_mask], dim=1)
            logits = model(input_ids=input_ids, attention_mask=attention_mask,
                           logits_to_keep=gold_ids.size(1) + 1, use_cache=False).logits
            nll = masked_gold_cross_entropy(logits, gold_ids, gold_mask)
            mode = 'train' if model.training else 'eval'
            token_count = int(gold_mask.sum())
            nll_value = float(nll.detach())
            self._metrics[mode]['supervised_nll'].append(nll_value)
            self._metrics[mode]['supervised_gold_tokens'].append(float(token_count))
            self._metrics[mode]['weighted_supervised_nll'].append(supervised_weight * nll_value)
            totals = getattr(self, '_sql_supervision_totals', None)
            if totals is None:
                totals = self._sql_supervision_totals = {'calls': 0, 'sequences': 0, 'tokens': 0, 'nll_token_sum': 0.0}
            totals['calls'] += 1
            totals['sequences'] += gold_ids.shape[0]
            totals['tokens'] += token_count
            totals['nll_token_sum'] += nll_value * token_count
            # 父类GRPO已在内部按累积步数缩放RL项，监督项也只缩放一次。
            return loss + supervised_weight * nll / self.current_gradient_accumulation_steps

    SQLPolicyTrainer.__name__ = 'SQLAnchoredGRPOTrainer' if mode_name == 'grpo_anchor' else 'SQLGAPOHDITrainer'
    return SQLPolicyTrainer
