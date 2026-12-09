"""Exact legacy, regime bonus, and one-GPU native-cache replay checks."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoTokenizer

from tests.test_additive_readiness import config, check_teacher_gate, check_legacy, trajectory
from tests.test_dyn_frontier_sanity import prompt, score_unique
from tests.test_post_readiness_sanity import make_batch
from verl import DataProto
from verl.trainer.ppo.evisd_ray_trainer import EviSDRayTrainer
from verl.trainer.ppo.evisd_teacher import build_evisd_action_mask
from verl.trainer.ppo.evisd_utils import apply_evisd_advantage_modulation
from verl.trainer.ppo.post_readiness import (
    DEFAULT_SHELL, LEGACY_MODE, REGIME_MODE, apply_additive_bonus, compute_regime_bonus,
    post_enabled, prepare_traces, readiness_mode, score_boundaries, validate_post_config, zero_adv_group_ratio,
)
from verl.trainer.ppo.ray_trainer import compute_advantage
from verl.trainer.ppo.teacher_privilege import modulation_and_metrics, validate_config as validate_frontier

REPO = Path(__file__).resolve().parents[1]
MODEL = REPO / "models/Qwen/Qwen2.5-3B-Instruct"
VALIDATION = REPO.parent / "experiments/evisd_direct_3b/validation"


def regime_config():
    cfg = config()
    cfg.post_readiness.injection_mode = "multiplicative"
    assert readiness_mode(cfg.post_readiness) == LEGACY_MODE
    cfg.post_readiness.mode = REGIME_MODE
    cfg.algorithm.evisd.enable_teacher = True
    cfg.algorithm.evisd.teacher_context = "evisd"
    cfg.algorithm.evisd.beta = 5
    cfg.teacher_privilege.enable_remaining_mask = True
    cfg.teacher_privilege.enable_hop_progressive = True
    validate_post_config(cfg)
    validate_frontier(cfg)
    return cfg


def check_math(tok, cfg):
    cases = [c for i in range(4) for c in trajectory(tok, f"t{i}", "group", "hotpotqa")]
    cases.extend(trajectory(tok, "singleton", "alone", "nq")[:1])
    cases.append(trajectory(tok, "direct", "group", "hotpotqa")[-1] | {"turn_step": 0})
    batch = make_batch(tok, cases)
    shape = batch.batch["response_mask"].shape
    margins = torch.tensor([[-10., 4., 5.5], [-8., 6., 4.5], [-9., 8., 8.5], [-11., 10., 7.5], [-12., 9., 0.]])
    post = cfg.post_readiness
    s1 = torch.tensor([4.,6.,8.,10.])
    first = post.alpha * ((s1-s1.mean()) / post.tau_turn1).clamp(-1,1)
    later = post.alpha * (torch.tensor([1.5,-1.5,.5,-2.5]) / post.tau_turn2plus).clamp(-1,1)
    assert first.sum().abs() < 1e-7 and later[0] > 0 and later[1] < 0 and later[3] < 0
    originals = []
    for scope in ("turn_full", "action_only"):
        post.token_scope = scope
        traces,_ = prepare_traces(batch,tok,DEFAULT_SHELL,4608,token_scope=scope)
        assert [len(t.turns) for t in traces] == [2,2,2,2,1,0]
        scores = {"readiness": margins}
        bonus, metrics = compute_regime_bonus(traces,scores,shape,post)
        expected = torch.zeros_like(bonus)
        for i in range(4):
            for k, value in enumerate((first[i], later[i])):
                row = 3*i+k
                text = cases[row]["response"]
                offsets = tok(text,add_special_tokens=False,return_offsets_mapping=True).offset_mapping
                start = text.index("<search>") if scope == "action_only" else 0
                cols = [j for j,(a,b) in enumerate(offsets) if b > start and b > a]
                expected[row, cols] = value
        torch.testing.assert_close(bonus, expected, atol=1e-8,rtol=0)
        scores_different = margins.clone()
        scores_different[:,0] += 100  # Change the pre-search format prior.
        scores_different[:,2] += 200  # Change later evidence without changing S1.
        other, _ = compute_regime_bonus(traces,{"readiness": scores_different},shape,post)
        assert torch.equal(bonus[:12:3],other[:12:3])
        assert not bonus[12:].count_nonzero()
        assert abs(metrics["post_readiness/k1_bonus_mean"]) < 1e-8  # Includes singleton with b=0.
        assert metrics["post_readiness/k1_clip_sat_ratio"] == .4
        assert not bonus[~batch.batch["response_mask"].bool()].count_nonzero()
        prompt_width = batch.batch["input_ids"].shape[1]-shape[1]
        assert not torch.nn.functional.pad(bonus,(prompt_width,0))[:,:prompt_width].count_nonzero()

        zero = torch.zeros_like(bonus)
        assert zero_adv_group_ratio(batch,zero)==1
        assert torch.equal(apply_additive_bonus(zero,bonus,"keep"),bonus)
        pre = batch.batch["response_mask"].float()*.05
        actual = apply_additive_bonus(pre,bonus,"keep")
        assert (actual[0] < 0).any()  # No legacy sign lock.
        assert torch.equal(actual[[2,5,8,11,13]],pre[[2,5,8,11,13]])
        originals.append(bonus)
    assert (originals[0]!=0).sum() > (originals[1]!=0).sum()
    print("Exact k1/k2 math, regime isolation, singleton=0, zero-GRPO shaping, sign crossing, masks OK",
          first.tolist(), later.tolist(), flush=True)


def cached_cases(tok):
    import pyarrow.parquet as pq

    helper = runpy.run_path(str(VALIDATION/"calibrate_regime_readiness.py"))
    pairs = json.loads((VALIDATION/"regime_calibration.json").read_text())["pairs"]
    selected = [x for x in pairs if x["checkpoints"][0]=="evisd200"]
    ids = {x["row"] for x in selected}
    old = helper["native_rows"]("evisd200", ids)
    new = helper["native_rows"]("evisd300", ids)
    metadata = pq.read_table(REPO/"data/searchR1_processed_direct/test.parquet", columns=["metadata"])["metadata"]
    counts = defaultdict(int)
    selected_outcomes = set()
    cases, metas, env, outcomes = [], [], [], []
    for p in selected:
        row = p["row"]
        source = p["source"]
        if counts[source] >= 2:
            continue
        ems = {old[row]["em"], new[row]["em"]}
        if ems == {1} or (source, len(ems)) in selected_outcomes:
            continue
        entries = []
        for label, event in [("evisd200",old[row]),("evisd300",new[row])]:
            assert event["source"] == source and event["question"] == old[row]["question"]
            specs = helper["replay"](tok,event,label)
            trace,_ = prepare_traces(make_batch(tok,specs),tok,DEFAULT_SHELL,4608,token_scope="turn_full")
            if len(trace[0].turns)<2:
                break
            entries.append((event,specs))
        if len(entries)!=2:
            continue
        for event,specs in entries:
            history=[]
            for spec, turn in zip(specs, event["turns"]):
                text = prompt(tok,event["question"],history)
                spec["prompt"] = tok.encode(text,add_special_tokens=False)[-4096:]
                cases.append(spec)
                metas.append(metadata[row].as_py())
                env.append({"question":event["question"],"ground_truth":{"target":event["golden_answers"]}})
                outcomes.append(event["em"])
                if turn["searched"]:
                    history.append((turn["action"],turn["observation"]))
        counts[source]+=1
        selected_outcomes.add((source, len(ems)))
    assert counts=={"nq":2,"hotpotqa":2},counts
    batch=make_batch(tok,cases)
    batch.non_tensor_batch.update(metadata=np.array(metas,dtype=object),env_kwargs=np.array(env,dtype=object),
                                  episode_rewards=np.array(outcomes,dtype=float))
    rewards=torch.zeros_like(batch.batch["response_mask"],dtype=torch.float32)
    rewards[:,0]=torch.tensor(outcomes,dtype=torch.float32)
    batch.batch["token_level_rewards"]=rewards
    return batch


def gpu_test(tok,cfg,path):
    from transformers import AutoModelForCausalLM

    assert torch.cuda.device_count()==1
    torch.cuda.reset_peak_memory_stats()
    model=AutoModelForCausalLM.from_pretrained(
        path,dtype=torch.bfloat16,local_files_only=True,attn_implementation="flash_attention_2",
    ).cuda().eval()
    batch=cached_cases(tok)
    cfg.post_readiness.token_scope = "turn_full"
    response_mask=batch.batch["response_mask"]
    traces,_=prepare_traces(batch,tok,DEFAULT_SHELL,4608,token_scope="turn_full")
    assert len(traces)==8 and all(len(t.turns)>=2 for t in traces)
    action_mask=build_evisd_action_mask(batch,tok,response_mask)

    def lps(payload):
        requests, indexes = [], []
        width=payload.batch["responses"].shape[1]
        for i,row in enumerate(payload.batch["input_ids"]):
            active=payload.batch["attention_mask"][i].bool()
            prefix=int(active[:-width].sum())
            ids=row[active].tolist()
            column=action_mask[i].nonzero(as_tuple=True)[0]
            positions=[prefix+j for j in column.tolist()]
            if not positions:
                continue
            indexes.append((i,column))
            requests.append((tuple(ids[:positions[-1]]),tuple(j-1 for j in positions),tuple(ids[j] for j in positions)))
        out=torch.zeros_like(response_mask,dtype=torch.float32)
        for (i,column),score in zip(indexes,score_unique(model,requests,tok.pad_token_id),strict=True):
            out[i,column]=score
        return DataProto.from_dict(tensors={"old_log_probs":out})

    def ref_rpc(payload):
        vals, probs = [], []
        for x in payload.batch.split(payload.meta_info["micro_batch_size"]):
            width=int(x["attention_mask"].sum(-1).max())
            margin,mass=score_boundaries(model,x["input_ids"][:,:width].cuda(),x["attention_mask"][:,:width].cuda(),
                                         x["boundary_positions"].cuda(),payload.meta_info["action_ids"])
            vals.append(margin.cpu())
            probs.append(mass.cpu())
        return DataProto.from_dict(tensors={"readiness":torch.cat(vals),"boundary_prob":torch.cat(probs)})

    trainer=SimpleNamespace(config=cfg,tokenizer=tok,_model_vocab_size=model.config.vocab_size,
                            actor_rollout_wg=SimpleNamespace(compute_log_prob=lps),
                            ref_policy_wg=SimpleNamespace(world_size=1,compute_post_readiness=ref_rpc))
    trainer._compute_teacher_log_probs=EviSDRayTrainer._compute_teacher_log_probs.__get__(trainer)
    base=compute_advantage(batch,"grpo").batch["advantages"]
    selections=[]
    EviSDRayTrainer._score_teacher_for_step(trainer,batch,{},None,selections)
    student=lps(batch).batch["old_log_probs"]
    teacher=batch.batch["teacher_log_probs"]
    mask,_,policy=modulation_and_metrics(selections,action_mask,teacher,student,"penalize")
    pre,_,_=apply_evisd_advantage_modulation(base,student,teacher,response_mask,mask,beta=5,evisd_lambda=.2,
                                             return_intermediates=True,search_score_policy=policy)
    assert len(selections)==len(batch) and any(s and s.has_evidence for s in selections)
    assert (pre != base).any() and zero_adv_group_ratio(batch,base) == .5
    bonus,metrics=EviSDRayTrainer._compute_post_readiness(trainer,batch)
    result=apply_additive_bonus(pre,bonus,"keep")
    assert torch.isfinite(pre).all() and torch.isfinite(result).all()
    assert bonus.count_nonzero() and torch.equal(result,pre+bonus)
    assert torch.equal(result[bonus==0],pre[bonus==0])
    used=defaultdict(list)
    for trace in traces:
        for k,turn in enumerate(trace.turns,1):
            used[trace.source,min(k,2)].append(bonus[turn.rows[0],turn.scoped_columns[0]].item())
    for (source,k),data in sorted(used.items()):
        print(source,"k1" if k==1 else "k2+",f"n={len(data)}",
              f"min/mean/max={min(data):+.6f}/{np.mean(data):+.6f}/{max(data):+.6f}")
    print("Real BF16 Dyn Frontier teacher + frozen-ref replay 4+4:",
          "peak GiB",round(torch.cuda.max_memory_allocated()/1024**3,3),
          "zero_adv_group_ratio",zero_adv_group_ratio(batch,base),metrics,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu",action="store_true")
    p.add_argument("--model",type=Path,default=MODEL)
    a=p.parse_args()
    torch.set_num_threads(2)
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    check_legacy(tok)
    check_teacher_gate()
    cfg=regime_config()
    assert post_enabled(cfg)
    check_math(tok,cfg)
    if a.gpu:
        gpu_test(tok,cfg,a.model)
