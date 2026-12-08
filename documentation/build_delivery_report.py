"""最终测试完成后整理交付入口；不训练、不修改模型选择或评分。"""
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/"experiments/cspider/final_test"
def read(p):return json.loads(p.read_text())
def main():
    deadline=time.monotonic()+4*3600
    while True:
        s=read(REPORT/"summary.json") if (REPORT/"summary.json").exists() else {}
        if s.get("status")=="completed":break
        if s.get("status")=="failed":raise RuntimeError("最终测试失败，停止生成完成版交付文档")
        if "--wait" not in sys.argv or time.monotonic()>deadline:raise RuntimeError("最终测试尚未完成")
        time.sleep(5)
    docs=ROOT/"docs";docs.mkdir(exist_ok=True)
    history=docs/"PROJECT_HISTORY.md"
    if not history.exists():history.write_text((ROOT/"README.md").read_text())
    rows=[]
    names={"base_model":"原始Qwen","sft_model":"选定SFT","dpo_model":"质控DPO"}
    for label,m in s["metrics"].items():
        sub=m["reliable_execution_subset"]
        rows.append(f"| {names[label]} | {m['execution_accuracy']:.2%} ({m['execution_match_count']}/2147) | {sub['execution_accuracy']:.2%} ({sub['execution_match_count']}/{sub['total']}) | {m['executable_rate']:.2%} |")
    table="\n".join(["| 模型 | 测试全量EX | 测试来源一致EX | 可执行率 |","| --- | ---: | ---: | ---: |",*rows])
    readme="""# SchemaTune-Qwen

基于Qwen3-4B-Instruct-2507的中文跨数据库Text-to-SQL项目：输入问题与完整Schema，生成SQLite SQL。覆盖数据核查、LoRA-SFT、消融、错误审计、偏好构造、DPO与保留测试评价。

## 最终测试

模型与生成/评分协议先冻结，再评价CSpider保留测试2147题、40个数据库。没有根据测试分数继续调参或更换检查点。

"""+table+"""

完整EM、子集覆盖率、修复/退步和运行条件见[最终测试结果](experiments/cspider/final_test/results.md)、[冻结协议](experiments/cspider/final_test/protocol.json)及[机器记录](experiments/cspider/final_test/summary.json)。项目EX不是官方Spider EX或Test Suite Accuracy。子集为预先固定来源一致规则筛选，不是人工金标，不能替代全量结果。

## 数据和技术栈

- 基座Qwen3-4B-Instruct-2507；LLaMA Factory 0.9.4、Transformers、PEFT/LoRA、TRL；V100 32GB、FP16/eager。固定版本见[环境清单](environment/release_versions.json)。
- CSpider原始train8659条；正式SFT5233条/145库；验证1034条/20库（来源一致703条）；保留测试2147条/40库。训练、验证、测试按数据库隔离。英文Spider用于来源核对，未作为新增英文SFT语料。
- 最终偏好版本160对/160问/90库，训练118对、内部留出42对，自然模型负例与程序构造各一半，仍为助手审核银标。内部留出库此前可能参加SFT，不是独立未见库测试。
- 代码与报告在本项目；数据、数据库、权重及大型输出在`/data/SchemaTune-Qwen`，不将大文件放入Git。

## 实验经过与选择

| 阶段 | 数据及对照 | 主要结论 |
| --- | --- | --- |
| Baseline与16题过拟合 | 原模型完整验证；固定16道训练题 | 训练链路能记住样本，不代替泛化验证 |
| 基础SFT与参数消融 | 同5233条；学习率、Q/V范围、dropout及检查点比较 | 小幅EX收益伴随退步；最低Loss不保证最高EX |
| Schema表达 | 同题同SQL，规则提示/全限定列；原模型和旧SFT补同提示对照 | 未超过既有候选 |
| 审计回放 | 同768背景+256次普通/派生回放，各128步 | 审计优于普通回放，但子集未超过起点 |
| 首轮偏好训练 | 547对；chosen-only SFT与DPO各70步 | DPO未超过冻结SFT |
| 偏好质控及学习率 | 118对、16步；5e-6 vs1e-6 | 验证集选择5e-6，原始数据/旧结果保留 |

最终SFT为lr2e-5第3轮，DPO从该SFT及同一冻结参考出发。质控DPO在验证集全量689/1034（66.63%）、来源一致498/703（70.84%）；同batch32冻结SFT为681/1034、494/703，仅是单次小幅改善。测试结果独立列于文首，不能混用验证分母。

## 复现入口

[本地复现说明](docs/REPRODUCE.md)包含数据来源、运行环境、实际提供的独立SFT/DPO配置、推理评分命令与绝对路径依赖。当前不是零配置安装包：只克隆代码不包含模型、数据库和历史采样来源，需保留或获取数据盘所列版本。已有输出拒绝覆盖。

| 目录 | 内容 |
| --- | --- |
| preprocessing | 数据清洗、来源核对、派生题与偏好构建、审核记录 |
| configs | 各阶段训练与推理配置；reproduction提供隔离输出的复现副本 |
| training | 实际调用LLaMA Factory的训练与协调入口 |
| inference | 原模型及Adapter的统一SQL生成 |
| evaluation | SQLite执行、固定Spider EM兼容、严格比较与最终测试协调 |
| experiments | 数据报告、实验结果、逐阶段指标与最终测试证据 |
| environment | 数据/评价环境和最终版本记录 |
| docs | 复现说明、讲解提纲及历史记录 |

## 局限与资料

单训练种子、多次验证选模、银标参考/偏好、公开基准预训练污染、单数据库执行偶合均限制结论。不宣称显著稳定提升；保留失败实验与新增退步，不将EM解析兼容改善当成纯语义收益。

- [Bad Case与注意事项](Bad_Case.md)
- [数据来源与评价约定](experiments/cspider_reference_quality/README.md)
- [偏好质控实验](experiments/cspider/preference_quality/results.md)
- [面试讲解与简历素材](docs/PROJECT_PRESENTATION.md)
- [历史阶段记录](docs/PROJECT_HISTORY.md)

CSpider官方入口：https://taolusi.github.io/CSpider-explorer/ 。官网声明CC BY-SA 4.0，保留CSpider/Spider及底层来源引用与派生修改说明；本地许可记录不代表逐项核验底层数据库权利。模型来源、数据SHA和框架版本均在各manifest中记录。本轮未发布到外部平台。
"""
    (ROOT/"README.md").write_text(readme)
    presentation="""# 项目讲解与简历素材

## 三分钟讲解顺序

1. 目标：中文问题和数据库Schema生成SQL，评价跨数据库泛化。
2. 数据：核查参考、执行环境和来源，5233条SFT；分库隔离，完整验证/来源一致子集分开报告。
3. 工程：Qwen4B+LoRA，Tokenizer与模板、FP16、Adapter、完整生成评价、真实OOM处理；冻结参考缓存支持双卡各跑独立DPO。
4. 迭代：学习率/LoRA范围/Schema/回放对照保留负面结果；Loss不是EX。
5. DPO：不把全部gold当chosen或EX0当rejected；剔除重复计数等错误、去重平衡并统一限定符写法。保留chosen-only SFT对照，解释训练偏好95%不代表生成正确率。
6. 结果：只按下面最终测试表讲测试收益；验证集选择过程与局限单独说明。

## 最终测试结果

"""+table+"""

## 简历草稿

构建基于Qwen3-4B的中文跨数据库Text-to-SQL微调项目，完成CSpider数据审计、5233条LoRA-SFT、固定SQL执行/结构评价及参数与数据消融；构建可追溯的160对质控偏好数据，完成SFT、追加SFT与DPO对照，并在2147题保留测试集统一评价。

数字收益如需加入，必须从上表计算并同时区分全量/子集，不将验证最高分写成测试成绩。未做人类反馈标注、PPO或GRPO，不写完整RLHF；DPO参考是冻结SFT，不是原始Qwen。

## 必须能解释的问题

- 原问题/参考SQL不一致时，为什么标风险而不照模型预测改答案。
- 训练Loss、内部偏好准确率、SQL可执行率、EX与EM分别衡量什么。
- 为什么要chosen-only SFT对照，为什么本轮新旧数据变化不能单项归因。
- 为什么chosen/rejected概率都下降，DPO偏好仍可能判对。
- 如何记录修复与退步，为什么当前结果不证明跨种子显著提升。
- 最终测试前冻结哪些内容；测试后为什么不再调参。

证据入口：README、Bad_Case、各实验results.md及final_test/{protocol.json,summary.json,results.md}。
"""
    (docs/"PROJECT_PRESENTATION.md").write_text(presentation)
    (REPORT/"delivery.json").write_text(json.dumps({"status":"completed","readme":"README.md","reproduce":"docs/REPRODUCE.md","presentation":"docs/PROJECT_PRESENTATION.md","historical_notes":"docs/PROJECT_HISTORY.md","test_protocol_frozen":True,"test_based_retuning":False},ensure_ascii=False,indent=2)+"\n")
    print("交付入口、复现说明和讲解材料已完成。",flush=True)
if __name__=="__main__":main()
