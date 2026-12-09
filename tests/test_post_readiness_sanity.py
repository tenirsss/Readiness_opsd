"""CPU regression tests and an optional single-4090 EviSD prompt/ref smoke test."""
import argparse
import json
import math
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.trainer.ppo.evisd_utils import apply_evisd_advantage_modulation
from verl.trainer.ppo.post_readiness import (
    DEFAULT_SHELL, action_boundary, apply_post_readiness, build_ref_batch,
    compute_modulation, post_enabled, prepare_traces, score_boundaries, validate_post_config,
)

HERE = Path(__file__).resolve().parents[1]
WORK = HERE.parent
MODEL = HERE/"models/Qwen/Qwen2.5-7B-Instruct"
REPLAY = WORK/"probe_exp_step2b_7b_multihop/multihop_pool.jsonl"


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False)


def make_batch(tok, cases):
    prompts = [x["prompt"] for x in cases]
    responses = [x["response"] if isinstance(x["response"],list) else encode(tok,x["response"]) for x in cases]
    pw = max(map(len,prompts))+2
    rw = max(map(len,responses))+3
    input_ids = torch.full((len(cases),pw+rw),tok.pad_token_id,dtype=torch.long)
    mask = torch.zeros_like(input_ids)
    for i,(p,r) in enumerate(zip(prompts,responses,strict=True)):
        input_ids[i,pw-len(p):pw] = torch.tensor(p)
        input_ids[i,pw:pw+len(r)] = torch.tensor(r)
        mask[i,pw-len(p):pw+len(r)] = 1
    meta = {k:np.array([x[k] for x in cases], dtype=object)
            for k in ("traj_uid","uid","turn_step","data_source","search_feedback","is_action_valid")}
    return DataProto.from_dict(tensors={"input_ids":input_ids,"attention_mask":mask,"responses":input_ids[:,pw:],
                                        "response_mask":mask[:,pw:]},non_tensors=meta)


def check_cpu(tok):
    ro = "<documents>First entry and supporting document.</documents>"
    prompt = encode(tok,"<|im_start|>user\nWho? <|im_end|>\n<|im_start|>assistant\n")
    responses = [
        ("a","g",0,"<answer>X</answer>",""),
        ("b","g",0,"<think>secret-b</think><search> a city </search>",ro),
        ("c","g",0,"think filler <think>s-secret</think><search>München</search>",ro),
        ("c","g",1,"<think>more hidden</think><search> next bridge </search>",ro),
        ("d","bad",0,"<think>unfinished <search> truncated",""),
        ("e","const",0,"<think>x</think><search>repeat one</search>",ro),
        ("f","const",0,"<search>repeat two</search>",ro),
        ("g","single",0,"<search>a separate query</search>",ro),
        ("b","g",0,"<think>secret-b</think><search> a city </search>",ro),
        ("e","const",1,"<think>closed</think><search>last attempt</search>","<documents>unfinished"),
        ("h","bad",0,"<think>open body <search>hidden</search>",ro),
        ("z","bad",0,"<search",""),
    ]
    cases = [{"traj_uid":t,"uid":u,"turn_step":k,"prompt":prompt,"response":response,"search_feedback":obs,
              "data_source":"nq" if u=="const" else "hotpotqa","is_action_valid":True}
             for t,u,k,response,obs in responses]
    # Emulate a sampled response whose BPE is different from re-encoding its text.
    noncanonical = encode(tok,"<think>more hidden</think><search>")+encode(tok," next")+encode(tok," bridge")+encode(tok," </search>")
    cases[3]["response"] = noncanonical
    batch = make_batch(tok,cases)
    traces,pair = prepare_traces(batch,tok,DEFAULT_SHELL,4096)
    assert [len(t.turns) for t in traces]==[0,1,2,0,1,1,1,0,0]
    assert [t.attempts for t in traces]==[0,1,2,1,2,1,1,1,1]
    assert traces[1].turns[0].rows == [1,8]
    expected_queries = {1:"a city", 2:"München",3:"next bridge"}
    for t in traces:
        if not t.turns:
            continue
        assert len(t.boundaries)==1+len(t.turns)
        assert all(tok.decode(t.ids[:p+1]).endswith("<") for p in t.boundaries)
        text = tok.decode(t.ids)
        assert not any(s in text for s in ("secret-b","more hidden","s-secret","think filler"))
        for turn in t.turns:
            row = turn.rows[0]
            if row in expected_queries:
                selected = tok.decode(batch.batch["responses"][row,turn.columns]).strip()
                assert expected_queries[row] in selected and "<search>" not in selected and "</search>" not in selected, selected
    route = build_ref_batch(traces,tok,pair,4)
    assert len(route)==5
    padded,n = pad_dataproto_to_divisor(route,8)
    assert len(padded)==8 and n==3 and len(unpad_dataproto(padded,n))==5
    shape = batch.batch["response_mask"].shape
    scores = {"readiness":torch.tensor([[0.,1.,0.],[0.,2.,6.],[3.,5.,0.],[1.,3.,0.],[0.,3.,0.]]),
              "boundary_prob":torch.full((5,3),.9)}
    mod,diagnostics = compute_modulation(traces,scores,shape,.2,1.)
    assert diagnostics["post_readiness/valid_turn_ratio"]==.6
    assert torch.equal(mod[8],mod[1]) and mod[1].min()<0 and mod[3].max()>0
    assert not mod[[0,4,5,6,7,9,10,11]].any()
    assert not mod[~batch.batch["response_mask"].bool()].any()
    scores["readiness"][0,1] = float("nan")
    bad,stats = compute_modulation(traces,scores,shape,.2,1.)
    assert torch.isfinite(bad).all() and all(math.isfinite(v) for v in stats.values())
    assert not bad[1].any() and not bad[8].any()
    after_empty,empty = compute_modulation([],None,shape,.2,1.)
    assert not after_empty.any() and not empty["post_readiness/valid_turn_ratio"]

    torch.manual_seed(21)
    mask = batch.batch["response_mask"]
    original = torch.randn(shape)*mask
    student,teacher = torch.randn(shape),torch.randn(shape)
    pre,_,pre_debug = apply_evisd_advantage_modulation(
        original,student,teacher,mask,mod.ne(0),evisd_lambda=.2,beta=5,return_intermediates=True)
    errors = []
    for enabled,weight in [(False,.2),(True,0.)]:
        config = OmegaConf.create({"post_readiness":{"enable":enabled,"lambda_post":weight}})
        assert not post_enabled(config)
        before = apply_post_readiness(original,pre,mod if post_enabled(config) else None)
        assert torch.equal(before,pre) and before is pre
        errors.append(float((before-pre).abs().max()))
    new = apply_post_readiness(original,pre,mod)
    formula = pre+original.abs()*mod
    assert torch.equal(new,formula)
    assert torch.isfinite(new).all() and torch.equal(new.sign(),original.sign())
    assert torch.equal(new[mod==0],pre[mod==0])
    assert torch.equal(apply_post_readiness(original,original,mod).sign(),original.sign())
    assert pre_debug["advantages_before"].equal(original)
    extremes = torch.tensor([torch.finfo(torch.float32).max,-torch.finfo(torch.float32).max,0.])
    safe = apply_post_readiness(extremes,extremes,torch.tensor([.2,-.2,.2]))
    assert torch.isfinite(safe).all() and torch.equal(safe.sign(),extremes.sign())
    config = OmegaConf.load(HERE/"verl/trainer/config/ppo_trainer.yaml")
    config.post_readiness.enable = True
    config.actor_rollout_ref.actor.use_kl_loss = True
    config.algorithm.evisd.enable = True
    config.env.env_name = "search"
    validate_post_config(config)
    config.post_readiness.lambda_post = .8
    try:
        validate_post_config(config)
    except ValueError as err:
        assert "abs(lambda_pre)" in str(err)
    else:
        raise AssertionError("Combined lambda bound was not checked")
    print(f"CPU tests passed; disable/zero maximum error {errors}; mixed batch {diagnostics}",flush=True)


def replay_batch(tok, path):
    from agent_system.environments.env_manager import SearchEnvironmentManager
    from agent_system.environments.env_package.search.projection import search_projection
    from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector

    cfg = OmegaConf.create({"data":{"max_prompt_length":4096,"truncation":"left","return_raw_chat":True},
                            "env":{"history_length":4}})
    manager = SearchEnvironmentManager(None,search_projection,cfg)
    collector = TrajectoryCollector(cfg,tok)
    cases,keys = [],[]
    with path.open(encoding="utf-8") as source:
        for row in map(json.loads,source):
            events = [row["raw_events"][h["event"]] for h in row["hops"][:2]]
            if len(events)!=2:
                continue
            acts,valids = search_projection([e["output"] for e in events])
            if not all(valids):
                continue
            manager.tasks = [row["question"]]
            manager.memory.reset(1)
            proto = SimpleNamespace(non_tensor_batch={"raw_prompt":[[]],"data_source":["hotpotqa"]})
            episode = []
            for k,(event,act) in enumerate(zip(events,acts,strict=True)):
                obs = manager.build_text_obs([""],init=k==0)
                encoded = collector.preprocess_single_sample(0,proto,{"text":obs})
                prompt = encoded["input_ids"][encoded["attention_mask"].bool()].tolist()
                assert tok.decode(prompt,skip_special_tokens=False).endswith("<|im_start|>assistant\n")
                doc = event["visible_observation"].strip().replace("<information>","<documents>",1)
                doc = re.sub(r"</information>$","</documents>",doc)
                assert doc.startswith("<documents>") and doc.endswith("</documents>")
                episode.append({"traj_uid":row["id"],"uid":row["id"],"turn_step":k,"prompt":prompt,
                                "response":event["output"],"search_feedback":doc,"is_action_valid":True,"data_source":"hotpotqa"})
                manager.memory.store({"search":[act],"information":[doc]})
            traces,_ = prepare_traces(make_batch(tok,episode),tok,DEFAULT_SHELL,4608)
            if len(traces[0].turns)!=2:
                continue
            cases.extend(episode)
            keys.append(row["id"])
            if len(keys)==5:
                break
    assert len(keys)==5
    return make_batch(tok,cases),keys


def check_gpu(tok,args):
    import torch.distributed as dist
    from torch.distributed.fsdp import CPUOffload, FullyShardedDataParallel, MixedPrecision
    from transformers import AutoModelForCausalLM

    from verl.models.transformers.monkey_patch import apply_monkey_patch
    from verl.utils.fsdp_utils import get_fsdp_wrap_policy
    from verl.trainer.ppo.evisd_ray_trainer import EviSDRayTrainer
    from verl.workers.fsdp_workers import ActorRolloutRefWorker

    assert torch.cuda.device_count()==1
    device = torch.device("cuda:0")
    batch,keys = replay_batch(tok,args.replay)
    traces,pair = prepare_traces(batch,tok,DEFAULT_SHELL,4608)
    assert len(traces)==5 and all(len(t.turns)==2 for t in traces)
    data = build_ref_batch(traces,tok,pair,2)
    with tempfile.TemporaryDirectory() as tmp:
        dist.init_process_group(backend="nccl",init_method=f"file://{tmp}/nccl",rank=0,world_size=1)
        try:
            ref = AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,local_files_only=True,
                                                       attn_implementation="flash_attention_2").eval()
            apply_monkey_patch(ref,use_remove_padding=True,ulysses_sp_size=1,use_fused_kernels=False)
            ref = FullyShardedDataParallel(ref,device_id=device,cpu_offload=CPUOffload(offload_params=True),
                                          auto_wrap_policy=get_fsdp_wrap_policy(ref),
                                          mixed_precision=MixedPrecision(param_dtype=torch.bfloat16)).eval()
            worker = SimpleNamespace(_is_ref=True,_is_lora=False,ulysses_sequence_parallel_size=1,
                                     world_size=1,ref_module_fsdp=ref)
            result = ActorRolloutRefWorker.compute_post_readiness(worker,data)
            assert set(result.batch.keys())=={"readiness","boundary_prob"}
            assert result.batch["readiness"].shape==(5,3)
            assert result.batch["readiness"].device.type=="cpu"
            rows = []
            for start in range(0,len(data),2):
                micro = data.batch[start:start+2]
                width = int(micro["attention_mask"].sum(-1).max())
                margin,probs,ids,top = score_boundaries(
                    ref,micro["input_ids"][:,:width].to(device),micro["attention_mask"][:,:width].to(device),
                    micro["boundary_positions"].to(device),pair,return_top5=True)
                assert torch.equal(margin.cpu(),result.batch["readiness"][start:start+2])
                assert torch.equal(probs.cpu(),result.batch["boundary_prob"][start:start+2])
                for i,key in enumerate(keys[start:start+2]):
                    for k in range(3):
                        top5 = [(tok.decode([j]),round(p,8)) for j,p in zip(ids[i,k].tolist(),top[i,k].tolist(),strict=True)]
                        r = {"id":key,"k":k,"action_ids":pair,"top5":top5,
                             "probability":probs[i,k].item(),"margin":margin[i,k].item()}
                        rows.append(r)
                        print(f"{key} t_{k} P(search+answer)={r['probability']:.6f} top5={top5}",flush=True)
            def rpc(payload):
                return ActorRolloutRefWorker.compute_post_readiness(worker,payload)
            config = OmegaConf.load(HERE/"verl/trainer/config/ppo_trainer.yaml")
            config.data.max_prompt_length = 4096
            config.data.max_response_length = 512
            config.post_readiness.enable = True
            config.post_readiness.micro_batch_size_per_gpu = 2
            trainer = SimpleNamespace(config=config,tokenizer=tok,
                                      ref_policy_wg=SimpleNamespace(world_size=1,compute_post_readiness=rpc))
            mod,metrics = EviSDRayTrainer._compute_post_readiness(trainer,batch)
            assert torch.isfinite(mod).all() and metrics["post_readiness/valid_turn_ratio"]==1, metrics
        finally:
            dist.destroy_process_group()
    args.calibration.write_text(json.dumps({"model":str(args.model.resolve()),"rows":rows,"metrics":metrics},
                                           ensure_ascii=False,indent=2)+"\n")
    assert len(rows)==15 and all(r["probability"]>=.1 for r in rows)
    print(f"FSDP ref and calibration passed, minimum action mass {min(r['probability'] for r in rows):.6f}",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=MODEL)
    parser.add_argument("--replay",type=Path,default=REPLAY)
    parser.add_argument("--calibration",type=Path,default=Path("/tmp/evisd_post_readiness_calibration.json"))
    parser.add_argument("--cpu-only",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(args.model,local_files_only=True,use_fast=True)
    check_cpu(tokenizer)
    if not args.cpu_only:
        check_gpu(tokenizer,args)
