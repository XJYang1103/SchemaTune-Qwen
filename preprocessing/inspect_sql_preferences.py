"""用实际框架注册表、Alpaca转换器和偏好处理器核对种子数据及标签掩码。"""
import argparse
import json
import os
from pathlib import Path
import sys
os.environ["CUDA_VISIBLE_DEVICES"]=""
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from transformers import AutoTokenizer
from llamafactory.data.parser import get_dataset_list
from llamafactory.data.converter import AlpacaDatasetConverter
from llamafactory.data.processor.pairwise import PairwiseDatasetProcessor
from llamafactory.data.template import get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments
from training.run_parameter_experiments import save
DATA=Path("/data/SchemaTune-Qwen/datasets/processed/cspider_preferences/pilot")

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--dataset-dir",type=Path,default=DATA);parser.add_argument("--report-dir",type=Path,default=ROOT/"experiments/cspider/dpo_preparation/data_format");cli=parser.parse_args();dataset=cli.dataset_dir
    args=DataArguments(template="qwen3_nothink",cutoff_len=3072,dataset_dir=str(dataset))
    tok=AutoTokenizer.from_pretrained("/data/qwen-project/models/Qwen3-4B-Instruct-2507",local_files_only=True)
    template=get_template_and_fix_tokenizer(tok,args);processor=PairwiseDatasetProcessor(template,tok,None,args)
    groups={};pair_rows=[json.loads(x) for x in (dataset/"pairs.jsonl").read_text().splitlines()]
    assert {r["db_id"] for r in pair_rows if r["split"]=="train"}.isdisjoint({r["db_id"] for r in pair_rows if r["split"]=="validation"})
    for group in ["train","validation"]:
        attr=get_dataset_list([f"sql_preference_{group}"],str(dataset))[0]
        converter=AlpacaDatasetConverter(attr,args)
        rs=json.loads((dataset/f"{group}_preference.json").read_text());chosen=json.loads((dataset/f"{group}_chosen_sft.json").read_text())
        assert len(rs)==len(chosen)>0
        lengths=[];response_tokens=0
        for r,s in zip(rs,chosen):
            assert (r["system"],r["instruction"],r["chosen"])==(s["system"],s["instruction"],s["output"])
            conv=converter(r)
            a,la,b,lb=processor._encode_data_example(conv["_prompt"],conv["_response"],conv["_system"],conv["_tools"],[],[],[])
            prompt,resp=template.encode_oneturn(tok,conv["_prompt"]+[conv["_response"][0]],conv["_system"],conv["_tools"])
            _,rejected=template.encode_oneturn(tok,conv["_prompt"]+[conv["_response"][1]],conv["_system"],conv["_tools"])
            if template.efficient_eos:resp+=[tok.eos_token_id];rejected+=[tok.eos_token_id]
            assert len(prompt)+max(len(resp),len(rejected))<=3072,"偏好样本会截断，需要处理后再训练"
            assert la[:len(prompt)]==[-100]*len(prompt) and lb[:len(prompt)]==[-100]*len(prompt)
            assert a[:len(prompt)]==b[:len(prompt)]==prompt
            assert [x for x in la if x!=-100]==resp and [x for x in lb if x!=-100]==rejected
            lengths.extend([len(a),len(b)]);response_tokens+=len(resp)+len(rejected)
        groups[group]={"pairs":len(rs),"max_sequence_tokens":max(lengths),"combined_chosen_rejected_tokens":sum(lengths),"response_tokens":response_tokens,"truncated_pairs":0,"prompt_labels_masked":True,"same_chosen_sft_rows_and_repetitions":True}
    save(cli.report_dir/"summary.json",{"status":"passed","actual_framework_processors_used":True,"groups":groups,"preference_split_database_overlap":False,"uses_gpu":False})
    print(json.dumps(groups,ensure_ascii=False))
if __name__=="__main__":main()
