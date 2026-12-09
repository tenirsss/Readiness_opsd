"""Zero-regression, exact unified-additive math, and one-GPU cache replay."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoTokenizer

from tests.test_additive_readiness import check_legacy, check_teacher_gate, trajectory
from tests.test_post_readiness_sanity import make_batch
from tests.test_regime_aware_readiness import regime_config
from verl import DataProto
from verl.trainer.ppo.evisd_ray_trainer import EviSDRayTrainer
from verl.trainer.ppo.evisd_utils import (
    CENTERED_PRE_MODE, LEGACY_PRE_MODE, apply_centered_pre_modulation, apply_evisd_advantage_modulation,
    validate_pre_config,
)
from verl.trainer.ppo.post_readiness import (
    DEFAULT_SHELL, apply_additive_bonus, compute_regime_bonus, prepare_traces, score_boundaries, teacher_enabled,
)
from verl.trainer.ppo.ray_trainer import compute_advantage

REPO = Path(__file__).resolve().parents[1]
MODEL = REPO / "models/Qwen/Qwen2.5-3B-Instruct"
VALIDATION = REPO.parent / "experiments/evisd_direct_3b/validation"


def v3_config():
    cfg = regime_config()
    assert cfg.algorithm.evisd.pre_injection_mode == LEGACY_PRE_MODE
    cfg.algorithm.evisd.pre_injection_mode = CENTERED_PRE_MODE
    validate_pre_config(cfg)
    return cfg


def test_legacy(tok):
    check_legacy(tok)
    check_teacher_gate()
    cfg = regime_config()
    validate_pre_config(cfg)
    assert teacher_enabled(cfg)
    advantages = torch.tensor([[0.4, -0.3], [0.0, 0.5], [0.75, -0.8]])
    delta = torch.tensor([[-10.0, -0.1], [0.5,0.4], [-0.8,0.6]])
    policy = torch.tensor([[1],[-1],[0]])
    response = torch.tensor([[1,1],[1,0],[1,1]])
    expected_score = torch.tanh(5.*delta)
    expected_score = torch.where(policy>0,expected_score.clamp_min(-1.+1e-6),expected_score)
    expected_score = torch.where(policy<0,-1.,expected_score)
    expected = (advantages+.2*advantages.abs()*expected_score*response)*response
    current,_ = apply_evisd_advantage_modulation(
        advantages,torch.zeros_like(delta),delta,response,beta=5,evisd_lambda=.2,search_score_policy=policy,
    )
    assert torch.equal(current,expected)
    post = torch.tensor([[.15,-.04],[.013,0.],[0.,-.05]])
    expected_v2 = torch.where(post!=0,expected+post,expected)
    assert torch.equal(apply_additive_bonus(current,post,"keep"),expected_v2)
    print("Dyn Frontier and v2 exact legacy max error: 0.0",flush=True)


def synthetic(tok, cfg, helper):
    specs=[c for source in ("hotpotqa","nq") for i in range(2)
           for c in trajectory(tok,f"{source}-{i}",source,source)]
    batch=make_batch(tok,specs)
    base=torch.zeros_like(batch.batch["response_mask"],dtype=torch.float32)
    batch.batch["advantages"]=base
    src,ans=helper["masks_for"](tok,batch)
    annotated=SimpleNamespace(has_evidence=True,empty_gap=False)
    covered=SimpleNamespace(has_evidence=True,empty_gap=True)
    no_gold=SimpleNamespace(has_evidence=False,empty_gap=False)
    selections=[annotated,covered,None,annotated,annotated,None,no_gold,no_gold,None,no_gold,no_gold,None]
    deltas=torch.full_like(base,1000)  # Huge values outside eligible spans must not shift the mean.
    for row,value in {0:-.35,1:100.,3:-.15,4:-.25,6:30.,7:-30.,9:30.,10:-30.}.items():
        deltas[row,src[row]]=value
    for row,value in {2:-.4,5:-.2,8:.04,11:.18}.items():
        deltas[row,ans[row]]=value
    expected=torch.zeros_like(base)
    gain = cfg.algorithm.evisd.pre_alpha / cfg.algorithm.evisd.pre_tau
    expected[0,src[0]]=-.10
    expected[3,src[3]]=+.10
    expected[2,ans[2]]=-.10
    expected[5,ans[5]]=+.10
    expected[8,ans[8]]=-.07
    expected[11,ans[11]]=+.07
    expected *= gain
    expected[1,src[1]] = -cfg.algorithm.evisd.pre_alpha
    cfg.algorithm.evisd.pre_center_scope="uid_role"
    pre,metrics,case=apply_centered_pre_modulation(
        batch, torch.zeros_like(deltas),deltas,src,ans,selections,cfg.algorithm.evisd,
    )
    torch.testing.assert_close(pre,expected,atol=3e-8,rtol=0)
    assert (case["evisd_bonus"][1,src[1]]==-.15).all()
    assert case["evisd_bonus"][1,src[1]].mean() < pre[case["search_mask"]].mean()
    assert metrics["pre_additive/src_empty_gap_token_ratio"]>0
    assert metrics["pre_additive/zero_adv_group_u_abs_mean"]>0

    extreme = deltas.clone()
    column = src[0].nonzero(as_tuple=True)[0][0]
    extreme[0, column] = -8.0
    _, extreme_metrics, extreme_case = apply_centered_pre_modulation(
        batch, torch.zeros_like(extreme), extreme, src, ans, selections, cfg.algorithm.evisd,
    )
    effective = extreme_case["search_mask"]
    ordinary = effective.clone()
    ordinary[0, column] = False
    bonus = extreme_case["evisd_bonus"]
    assert (bonus[ordinary] < cfg.algorithm.evisd.pre_alpha).all()
    assert abs(bonus[effective].mean().item()) < 1e-6
    assert abs(extreme_metrics["pre_additive/src_clip_sat_ratio"] - 1 / int(effective.sum())) < 1e-6
    extreme[0, column] = -80.0
    _, _, further_case = apply_centered_pre_modulation(
        batch, torch.zeros_like(extreme), extreme, src, ans, selections, cfg.algorithm.evisd,
    )
    assert torch.equal(bonus, further_case["evisd_bonus"])
    print("Outlier test passed, ordinary tokens below +alpha and search mean within 1e-6", flush=True)

    cfg.algorithm.evisd.pre_center_scope="uid_role_turn"
    _,_,by_turn=apply_centered_pre_modulation(
        batch,torch.zeros_like(deltas),deltas,src,ans,selections,cfg.algorithm.evisd,
    )
    changed=deltas.clone()
    changed[4,src[4]]-=100.
    _,_,other=apply_centered_pre_modulation(
        batch,torch.zeros_like(deltas),changed,src,ans,selections,cfg.algorithm.evisd,
    )
    assert torch.equal(by_turn["evisd_bonus"][[0,3]],other["evisd_bonus"][[0,3]])
    assert torch.equal(by_turn["evisd_bonus"][ans],case["evisd_bonus"][ans])
    cfg.algorithm.evisd.pre_center_scope="uid_role"

    traces,_=prepare_traces(batch,tok,DEFAULT_SHELL,4608,token_scope="turn_full")
    scores={"readiness":torch.tensor([[0.,1.,0.],[0.,2.,3.],[0.,3.,2.],[0.,2.,1.]])}
    post,_=compute_regime_bonus(traces,scores,base.shape,cfg.post_readiness)
    result=apply_additive_bonus(pre,post,"keep")
    assert torch.equal(result,pre+post)
    assert post.count_nonzero() and pre[case["search_mask"]].count_nonzero() and pre[ans].count_nonzero()
    assert torch.equal(result[ans],pre[ans]) and not result[~batch.batch["response_mask"].bool()].count_nonzero()
    prompt_length=batch.batch["input_ids"].shape[1]-base.shape[1]
    assert not torch.nn.functional.pad(result,(prompt_length,0))[:,:prompt_length].count_nonzero()
    print("All four branches, uid_role/uid_role_turn isolation, zero-GRPO shaping and masks OK",flush=True)


def real_replay(tok,cfg,model_path,helper):
    from transformers import AutoModelForCausalLM

    assert torch.cuda.device_count()==1
    model=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,dtype=torch.bfloat16,
                                              attn_implementation="flash_attention_2").cuda().eval()
    pairs=json.loads((VALIDATION/"regime_calibration.json").read_text())["pairs"]
    subset=[q for q in pairs if q["row"] in {2649,2398,31085,30505}]
    assert len(subset)==4
    batch=helper["replay_pairs"](tok,subset)
    src,ans=helper["masks_for"](tok,batch)
    selections=[]
    teacher=helper["build_evisd_teacher_batch"](
        batch,tok,4096,privilege_config=cfg.teacher_privilege,privilege_stats_out=selections,
        model_vocab_size=model.config.vocab_size,
    )
    student_logp,teacher_logp=helper["score_batches"](model,tok,[batch,teacher],src|ans)
    base=compute_advantage(batch,"grpo").batch["advantages"]
    pre,metrics,trace_pre=apply_centered_pre_modulation(
        batch,student_logp,teacher_logp,src,ans,selections,cfg.algorithm.evisd,
    )
    _, _, raw_groups = helper["raw_and_centered"](
        batch, teacher_logp - student_logp, src, ans, selections,
    )

    def ref_rpc(payload):
        vals, masses = [], []
        for sample in payload.batch.split(payload.meta_info["micro_batch_size"]):
            width = int(sample["attention_mask"].sum(-1).max())
            value,mass=score_boundaries(
                model,sample["input_ids"][:,:width].cuda(),sample["attention_mask"][:,:width].cuda(),
                sample["boundary_positions"].cuda(),payload.meta_info["action_ids"],
            )
            vals.append(value.cpu())
            masses.append(mass.cpu())
        return DataProto.from_dict(tensors={"readiness":torch.cat(vals),"boundary_prob":torch.cat(masses)})

    trainer=SimpleNamespace(config=cfg,tokenizer=tok,ref_policy_wg=SimpleNamespace(world_size=1,compute_post_readiness=ref_rpc))
    post,after_metrics=EviSDRayTrainer._compute_post_readiness(trainer,batch)
    result=apply_additive_bonus(pre,post,"keep")
    assert torch.isfinite(pre).all() and torch.isfinite(post).all() and torch.isfinite(result).all()
    assert torch.equal(result,pre+post) and torch.equal(result[ans],pre[ans])
    assert torch.equal(result[(trace_pre["evisd_bonus"]==0)&(post==0)],base[(trace_pre["evisd_bonus"]==0)&(post==0)])
    assert metrics["pre_additive/zero_adv_group_u_abs_mean"]>0

    def report(label, values, saturation):
        assert len(values)
        print(label, f"n={len(values)} min/mean/max={values.min():+.6f}/{values.mean():+.6f}/{values.max():+.6f}",
              f"saturation={saturation:.2%}",flush=True)

    for role, mask_key, metric in (("search", "search_mask", "src"), ("answer", "answer_mask", "ans")):
        groups = [np.asarray(v) for (_, r), v in raw_groups.items() if r == role and len(v)]
        centered = np.concatenate([v - v.mean() for v in groups])
        alpha = cfg.algorithm.evisd.pre_alpha
        legacy = np.clip(centered, -alpha, alpha)
        report(f"pre {role} center-then-clip", legacy, np.mean(np.abs(centered) > alpha))
        print(f"pre {role} old +alpha/-alpha walls={np.mean(legacy == alpha):.2%}/{np.mean(legacy == -alpha):.2%}")
        values = trace_pre["evisd_bonus"][trace_pre[mask_key]]
        report(f"pre {role} bound-then-center", values, metrics[f"pre_additive/{metric}_clip_sat_ratio"])
        assert abs(values.mean().item()) < 1e-6
    print("pre redundant tokens",int(trace_pre["redundant_mask"].sum()),"zero-group mean abs",
          metrics["pre_additive/zero_adv_group_u_abs_mean"])
    by_k=defaultdict(list)
    traces,_=prepare_traces(batch,tok,DEFAULT_SHELL,4608,token_scope="turn_full")
    assert len(traces)==8 and sum(t.source=="nq" for t in traces)==4
    for t in traces:
        for k,turn in enumerate(t.turns,1):
            by_k[min(k,2)].append(post[turn.rows[0],turn.scoped_columns[0]])
    for k in (1,2):
        value=torch.stack(by_k[k])
        report("post k1" if k==1 else "post k2+",value,after_metrics[
            "post_readiness/k1_clip_sat_ratio" if k==1 else "post_readiness/k2p_clip_sat_ratio"])
    print("BF16 unified replay passed, peak allocated GiB",
          round(torch.cuda.max_memory_allocated()/1024**3,3),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu",action="store_true")
    parser.add_argument("--model",type=Path,default=MODEL)
    args=parser.parse_args()
    torch.set_num_threads(2)
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    helper=runpy.run_path(str(VALIDATION/"audit_v3_pre_readiness.py"))
    test_legacy(tok)
    cfg=v3_config()
    synthetic(tok,cfg,helper)
    if args.gpu:
        real_replay(tok,cfg,args.model,helper)
