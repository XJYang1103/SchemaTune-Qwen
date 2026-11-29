# 当前训练数据长度统计

使用当前注册数据对应的 system/user/assistant 角色，以及实际 LLaMA Factory `qwen3_nothink` 模板编码。包含 Schema、问题、答案、角色标记和结束符；没有截断，没有加载模型权重，也没有启动训练。

| 数据 | 样本数 | P50 | P95 | P99 | 最大长度 | 超过 2048 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| training | 5233 | 373 | 1132 | 1560 | 3010 | 48 |
| validation | 1034 | 325 | 841 | 905 | 932 | 0 |

## 结论

当前选择 `cutoff_len: 3072`，完整覆盖这版数据。此前 4096 是旧数据阶段的保守建议，本次以实际数据和训练模板统计更新为 3072。数据、模板、提示词发生变化后才需要重新确认。

`cutoff_len` 限制完整训练序列，`max_new_tokens` 只限制推理新生成的答案；两者不能混用。动态 padding 不会把每条短样本都填满 3072。长度覆盖不等于显存验收通过，训练 batch 和显存需要后续实跑确定。

## 文件与代码

- `summary.json`：分位数、最大值、超长数量、最长样本及来源哈希。
- `details.jsonl`：逐样本的 prompt_tokens、response_tokens、total_tokens，后续选择长样本显存测试时可直接使用。
- 实现：`preprocessing/inspect_lengths.py`，44—48 行调用训练模板并累计完整序列长度。

```bash
cd /home/SFT_project/SchemaTune-Qwen
/home/xiejinyang/miniforge3/envs/llamafactory/bin/python preprocessing/inspect_lengths.py --report-dir experiments/cspider/sequence_lengths
```

本步验收完成：最新数据已统计，训练长度已确定。小样本过拟合、训练显存测试和正式 SFT 均尚未开展。
