"""将DPO策略放在GPU0、冻结参考放在GPU1，保持原始DPO目标不变。"""
import json
from pathlib import Path
import sys
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training.run_parameter_experiments import save

def install(config):
    from transformers import Seq2SeqTrainingArguments
    original_post_init=Seq2SeqTrainingArguments.__post_init__
    def single_policy_post_init(self):
        original_post_init(self)
        # 两卡可见但只有一个训练副本；另一卡仅服务冻结参考模型。
        self._n_gpu=1
    Seq2SeqTrainingArguments.__post_init__=single_policy_post_init
    from llamafactory.train.dpo.trainer import CustomDPOTrainer
    original_init=CustomDPOTrainer.__init__
    def dual_init(self,*args,**kwargs):
        # 单进程两模型分工；禁止Trainer自动将策略复制成DataParallel。
        training_args=kwargs["args"]
        device=training_args.device
        assert device==torch.device("cuda:0") and torch.cuda.device_count()==2
        training_args._n_gpu=1
        original_init(self,*args,**kwargs)
        self.args._n_gpu=1
        assert self.ref_model is not None
        assert not any(p.requires_grad for p in self.ref_model.parameters())
        assert all(p.device==torch.device("cuda:0") for p in self.model.parameters())
        assert not self.is_deepspeed_enabled
        # 同一参考模型移动前后核对概率；不更新权重，不进行显存压力测试。
        probe=torch.tensor([[1,2,3,4]],device="cuda:0")
        with torch.no_grad():
            before=self.ref_model(input_ids=probe,use_cache=False).logits.float().log_softmax(-1).gather(-1,probe.unsqueeze(-1)).cpu()
        self.ref_model.to("cuda:1")
        self.ref_model.eval()
        with torch.no_grad():
            after=self.ref_model(input_ids=probe.to("cuda:1"),use_cache=False).logits.float().log_softmax(-1).gather(-1,probe.to("cuda:1").unsqueeze(-1)).cpu()
        difference=float((before-after).abs().max())
        assert difference<1e-4, difference
        assert all(p.device==torch.device("cuda:1") for p in self.ref_model.parameters())
        torch.cuda.empty_cache()
        save(Path(self.args.output_dir).parent/"device_placement.json",{
            "policy_device":"cuda:0","reference_device":"cuda:1","trainer_n_gpu":self.args.n_gpu,
            "reference_trainable_parameters":0,"reference_transfer_max_logp_difference":difference,
            "reference_adapter":str(self.finetuning_args.ref_model_adapters),
            "method":"原始完整logits与DPO损失；只移动参考模型与输入，并将参考logp传回策略卡。"})
        print("双卡分工已核验：策略cuda:0，冻结参考cuda:1，参考概率差异",difference,flush=True)
    def reference_logps(self,model,batch):
        # 参考侧不构建梯度，传回的仅为每个答案的概率和。
        policy_device=batch["input_ids"].device
        ref_batch={k:v.to("cuda:1") if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
        with torch.no_grad():
            output=self.concatenated_forward(self.ref_model,ref_batch,is_ref_model=True)
            chosen=output["chosen_logps"].to(policy_device)
            rejected=output["rejected_logps"].to(policy_device)
        return chosen,rejected
    CustomDPOTrainer.__init__=dual_init
    CustomDPOTrainer.compute_reference_log_probs=reference_logps

if __name__=="__main__":
    import yaml
    config=Path(sys.argv[1])
    cfg=yaml.safe_load(config.read_text())
    assert cfg["stage"]=="dpo" and cfg.get("ref_model") and cfg.get("ref_model_adapters")
    install(config)
    from training.run_preference_pilot import child
    child(config)
    profile_path=Path(cfg["output_dir"]).parent/"training_profile.json"
    profile=json.loads(profile_path.read_text())
    profile["device_peaks"]={str(i):{"allocated_gib":round(torch.cuda.max_memory_allocated(i)/1024**3,3),"reserved_gib":round(torch.cuda.max_memory_reserved(i)/1024**3,3)} for i in range(2)}
    profile["execution_mode"]="single_process_policy_gpu0_reference_gpu1"
    save(profile_path,profile)
