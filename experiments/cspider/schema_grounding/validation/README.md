# Schema实验：同提示验证结果

每组在完全相同提示下对比三个模型；跨组Schema不同，不能声称输入相同。

| 实验 | 模型 | 全量EX | 来源一致EX | 可执行率 | 原始EM | 规范化EM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| sft_schema_rules | candidate | 64.60% | 67.71% | 91.78% | 59.67% | 59.67% |
| sft_schema_rules | previous_model | 64.70% | 68.85% | 92.26% | 59.57% | 59.57% |
| sft_schema_rules | base_model | 64.60% | 66.57% | 97.58% | 9.77% | 31.82% |
| sft_qualified_schema | candidate | 64.70% | 67.99% | 93.91% | 59.67% | 59.67% |
| sft_qualified_schema | previous_model | 64.41% | 68.56% | 91.78% | 57.54% | 57.35% |
| sft_qualified_schema | base_model | 63.73% | 66.29% | 95.74% | 4.93% | 21.08% |

每次评价1034题；来源一致子集703题、覆盖率67.99%。统一贪心生成、FP16、batch16及SQL超时10秒，失败保留在分母。测试集未使用。

逐题数据路径见summary.json；同提示修复和退步见各实验comparisons目录。单种子结果不等于稳定显著提升。
