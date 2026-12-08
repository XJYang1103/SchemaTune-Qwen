"""缓存冻结SFT参考概率后单卡训练DPO；保持原始目标和官方数据整理方式。"""
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import torch
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training.run_parameter_experiments import save

def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def batch_key(batch):
    # 含完整padding和labels，不能把不同掩码或批形状误作同一参考前向。
    digest=hashlib.sha256()
    for name,value in sorted(batch.items()):
        if not isinstance(value,torch.Tensor):
            if value is not None:raise TypeError(f"缓存仅支持当前纯文本张量输入：{name}")
            continue
        cpu=value.detach().cpu().contiguous()
        digest.update(json.dumps([name,str(cpu.dtype),list(cpu.shape)]).encode())
        digest.update(cpu.numpy().tobytes())
    return digest.hexdigest()

def evaluate_preferences(trainer,output):
    datasets=trainer.eval_dataset
    if datasets is None:
        save(output/"summary.json",{"status":"not_available","reason":"未传偏好内部留出数据"})
        return
    if not isinstance(datasets,dict):datasets={"validation":datasets}
    was_training=trainer.model.training
    trainer.model.eval()
    records=[]
    beta=float(trainer.beta)
    try:
        for name,dataset in datasets.items():
            for index in range(len(dataset)):
                batch=trainer._prepare_inputs(trainer.data_collator([dataset[index]]))
                # 初始化策略尚未交给prepare_model；显式复用同一accelerator的FP16上下文。
                with torch.no_grad(),trainer.accelerator.autocast():
                    out=trainer.concatenated_forward(trainer.model,batch)
                chosen=float(out["chosen_logps"].item());rejected=float(out["rejected_logps"].item())
                ref_chosen,ref_rejected=trainer._reference_logp_cache[batch_key(batch)]
                chosen_reward=beta*(chosen-ref_chosen);rejected_reward=beta*(rejected-ref_rejected)
                records.append({"split":name,"index":index,"key":batch_key(batch),
                    "policy_chosen_logp":chosen,"policy_rejected_logp":rejected,
                    "reference_chosen_logp":ref_chosen,"reference_rejected_logp":ref_rejected,
                    "chosen_reward":chosen_reward,"rejected_reward":rejected_reward,
                    "reward_margin":chosen_reward-rejected_reward,
                    "preference_correct":int(chosen_reward>rejected_reward)})
                del batch,out
    finally:trainer.model.train(was_training)
    assert records
    mean=lambda key:sum(r[key] for r in records)/len(records)
    summary={"status":"completed","total":len(records),"preference_accuracy":mean("preference_correct"),
        "chosen_reward_mean":mean("chosen_reward"),"rejected_reward_mean":mean("rejected_reward"),"reward_margin_mean":mean("reward_margin"),
        "chosen_logp_mean":mean("policy_chosen_logp"),"rejected_logp_mean":mean("policy_rejected_logp"),
        "scope":"偏好内部留出，仅诊断相对参考偏好与答案logp，不是独立SQL生成EX",
        "initial_identity_note":"初始策略保留FP32 LoRA、冻结参考合并为FP16，同SFT存在数值差异；初始偏好准确率不要求50%，也不应解释为初始泛化能力。"}
    output.mkdir(parents=True,exist_ok=True)
    save(output/"summary.json",summary)
    (output/"details.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records))

def install(config):
    from llamafactory.train.dpo.trainer import CustomDPOTrainer
    original_init=CustomDPOTrainer.__init__
    holder={}
    cfg=yaml.safe_load(config.read_text())
    assert cfg["stage"]=="dpo" and cfg.get("ref_model") and cfg.get("ref_model_adapters")
    assert cfg["per_device_train_batch_size"]==1
    assert cfg.get("per_device_eval_batch_size",8)==1,"缓存固定微批1，评价也必须使用微批1"
    assert cfg.get("pref_loss","sigmoid")=="sigmoid"
    def cached_init(self,*args,**kwargs):
        original_init(self,*args,**kwargs)
        assert self.args.n_gpu==1 and self.accelerator.num_processes==1
        assert self.ref_model is not None and self.ref_model is not self.model
        assert not any(p.requires_grad for p in self.ref_model.parameters())
        assert any(p.requires_grad for p in self.model.parameters())
        assert self.finetuning_args.use_ref_model
        assert self.ld_alpha is None,"当前缓存入口未核验长短分解目标"
        device=self.args.device
        assert device.type=="cuda"
        started=time.perf_counter()
        # 暂存策略到CPU，释放参考全logits计算所需显存；不改变模型精度。
        self.model.to("cpu")
        gc.collect();torch.cuda.empty_cache()
        self.ref_model.eval()
        cache={};sample_keys=[];datasets={"train":self.train_dataset}
        if isinstance(self.eval_dataset,dict):
            datasets.update({"eval_"+k:v for k,v in self.eval_dataset.items()})
        elif self.eval_dataset is not None:datasets["eval"]=self.eval_dataset
        dataset_counts={};dataset_fingerprints={};probe_features=[]
        for name,dataset in datasets.items():
            assert dataset is not None
            dataset_counts[name]=len(dataset)
            dataset_fingerprints[name]=getattr(dataset,"_fingerprint",None)
            for index in range(len(dataset)):
                feature=dataset[index]
                cpu_batch=self.data_collator([feature])
                assert cpu_batch["input_ids"].shape[0]==2
                key=batch_key(cpu_batch)
                sample_keys.append({"split":name,"index":index,"key":key})
                if key not in cache:
                    batch=self._prepare_inputs(cpu_batch)
                    with torch.no_grad(),self.compute_loss_context_manager():
                        out=self.concatenated_forward(self.ref_model,batch,is_ref_model=True)
                    chosen=out["chosen_logps"].detach().float().cpu()
                    rejected=out["rejected_logps"].detach().float().cpu()
                    assert chosen.shape==rejected.shape==(1,)
                    assert torch.isfinite(chosen).all() and torch.isfinite(rejected).all()
                    cache[key]=[float(chosen.item()),float(rejected.item())]
                    del batch,out,chosen,rejected
                if index in {0,len(dataset)//2,len(dataset)-1}:probe_features.append((name,index,feature))
                if (index+1)%50==0 or index+1==len(dataset):
                    print(f"冻结参考缓存{name}：{index+1}/{len(dataset)}",flush=True)
        checks=[]
        # 只核验缓存实现所必需的等价性，不执行batch压力测试或参数更新。
        for name,index,feature in probe_features:
            cpu_batch=self.data_collator([feature]);key=batch_key(cpu_batch)
            batch=self._prepare_inputs(cpu_batch)
            with torch.no_grad(),self.compute_loss_context_manager():
                out=self.concatenated_forward(self.ref_model,batch,is_ref_model=True)
            actual=torch.cat([out["chosen_logps"],out["rejected_logps"]]).detach().float().cpu()
            stored=torch.tensor(cache[key],dtype=torch.float32)
            difference=float((actual-stored).abs().max())
            assert difference<=1e-5,(name,index,difference)
            checks.append({"split":name,"index":index,"max_logp_difference":difference})
            del out,batch,actual,stored
        # workflow、accelerator等仍可能持有参考对象，所以先迁到CPU再清空Trainer引用。
        self.ref_model.to("cpu")
        assert all(p.device.type=="cpu" for p in self.ref_model.parameters())
        self.ref_model=None
        gc.collect();torch.cuda.empty_cache()
        self.model.to(device)
        assert all(p.device==device for p in self.model.parameters())
        self._reference_logp_cache=cache
        self._reference_cache_hits=0
        adapter=Path(cfg["ref_model_adapters"])
        report={"status":"ready","reference_base":cfg["ref_model"],"reference_adapter":str(adapter),
            "reference_adapter_sha256":{name:file_sha(adapter/name) for name in ["adapter_config.json","adapter_model.safetensors"]},
            "config_sha256":file_sha(config),"datasets":dataset_counts,"dataset_fingerprints":dataset_fingerprints,
            "unique_batches":len(cache),"collator":"LLaMA Factory PairwiseDataCollatorWithPadding, pad_to_multiple_of=8, micro_batch=1",
            "key":"sha256 of all input tensors: sorted name, dtype, full shape and bytes including padding/labels",
            "checks":checks,"elapsed_seconds":round(time.perf_counter()-started,2),
            "reference_gpu_resident_during_training":False,"reference_trainable_parameters":0,
            "cache_miss_policy":"raise; never disable adapter or fall back to base model",
            "objective":"original sigmoid DPO with exact cached frozen-reference sequence logps"}
        target=Path(self.args.output_dir).parent
        save(target/"reference_cache.json",{"metadata":report,"samples":sample_keys,"logps":cache})
        save(target/"reference_cache_summary.json",report)
        holder["trainer"]=self
        evaluate_preferences(self,target/"preference_validation_before")
        print("参考缓存等价核验通过；冻结参考已移出GPU，开始单卡策略训练。",flush=True)
    def reference_logps(self,model,batch):
        assert batch["input_ids"].shape[0]==2,"缓存只核验微批1"
        key=batch_key(batch)
        if key not in self._reference_logp_cache:raise RuntimeError("参考缓存缺失：输入、padding或labels改变，禁止回退参考模型")
        scores=self._reference_logp_cache[key]
        self._reference_cache_hits+=1
        device=batch["input_ids"].device
        return torch.tensor([scores[0]],device=device,dtype=torch.float32),torch.tensor([scores[1]],device=device,dtype=torch.float32)
    CustomDPOTrainer.__init__=cached_init
    CustomDPOTrainer.compute_reference_log_probs=reference_logps
    return holder

def main():
    config=Path(sys.argv[1])
    holder=install(config)
    from training.run_preference_pilot import child
    child(config)
    cfg=yaml.safe_load(config.read_text());target=Path(cfg["output_dir"]).parent
    trainer=holder["trainer"]
    evaluate_preferences(trainer,target/"preference_validation_after")
    before_path=target/"preference_validation_before/details.jsonl"
    after_path=target/"preference_validation_after/details.jsonl"
    if before_path.exists() and after_path.exists():
        before=[json.loads(r) for r in before_path.read_text().splitlines()]
        after=[json.loads(r) for r in after_path.read_text().splitlines()]
        assert [r["key"] for r in before]==[r["key"] for r in after]
        delta=[{"key":a["key"],"chosen_logp_delta":a["policy_chosen_logp"]-b["policy_chosen_logp"],
                "rejected_logp_delta":a["policy_rejected_logp"]-b["policy_rejected_logp"],
                "margin_delta":a["reward_margin"]-b["reward_margin"]} for b,a in zip(before,after)]
        save(target/"preference_validation_change.json",{"total":len(delta),
             "chosen_logp_delta_mean":sum(r["chosen_logp_delta"] for r in delta)/len(delta),
             "rejected_logp_delta_mean":sum(r["rejected_logp_delta"] for r in delta)/len(delta),
             "reward_margin_delta_mean":sum(r["margin_delta"] for r in delta)/len(delta),
             "chosen_logp_decreased_count":sum(r["chosen_logp_delta"]<0 for r in delta),"details":delta})
    profile_path=target/"training_profile.json"
    profile=json.loads(profile_path.read_text())
    profile.update(execution_mode="single_gpu_policy_cached_frozen_sft_reference",reference_cache_hits=holder["trainer"]._reference_cache_hits,
                   reference_cache_summary=str(target/"reference_cache_summary.json"),entry_sha256=file_sha(__file__))
    save(profile_path,profile)
if __name__=="__main__":main()
