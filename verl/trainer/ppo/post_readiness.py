"""Bounded, post-retrieval credit for the original per-turn EviSD rollout layout."""

import math
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from os.path import commonprefix

import numpy as np
import torch
from verl.trainer.ppo.evisd_utils import CENTERED_PRE_MODE, DF_FKL_PRE_MODE, HCR_PRE_MODE
from verl.trainer.ppo.teacher_privilege import supporting_sentences

DEFAULT_SHELL = "<think>\n\n</think>\n<"
DIRECT_ACT_SHELL = "<think>\n\n</think>\n"
SEARCH_MARKER = re.compile(r"</?search(?=[>\s]|$)", re.I)
SEARCH = re.compile(r"<search>(.*?)</search>", re.I | re.S)
ACTION_SPAN = re.compile(r"<(search|answer)>.*?</\1>", re.I | re.S)
STRUCTURE = re.compile(r"</?(?:think|search|answer|documents|information)>", re.I)
THINK = re.compile(r"<think>.*?</think>", re.I | re.S)
OBSERVATION = re.compile(r"<(documents|information)>(.*?)</\1>", re.I | re.S)
GROUP_EPS = 1e-6
ADDITIVE_MODE = "additive_pbrs"
REGIME_MODE = "regime_aware_additive"
LEGACY_MODE = "group_zscore_mult"
HCR_POST_MODE = "hcr_turn_reweight"
POE_MODE = "poe_log_ratio"
CF_ATTR_POE_MODE = "cf_attr_poe"
CF_ATTR_TRAJ_POE_MODE = "cf_attr_traj_poe"
CF_ATTR_POE_MODES = {CF_ATTR_POE_MODE, CF_ATTR_TRAJ_POE_MODE}
HINDSIGHT_NS_MODE = "hindsight_ns"
HINDSIGHT_NEC_MODES = {"dual_max", "loo_only"}
CF_CENTER_SCOPES = {"uid_k", "uid_k_outcome", "uid_k_pos_only"}
CF_SCALE_SCOPES = {"per_step", "global"}
ADDITIVE_MODES = {ADDITIVE_MODE, REGIME_MODE}


def readiness_mode(post):
    get = getattr(post, "get", lambda key, default: getattr(post, key, default))
    mode = get("mode", LEGACY_MODE)
    if mode != LEGACY_MODE:
        return mode
    injection = get("injection_mode", "multiplicative")
    return LEGACY_MODE if injection == "multiplicative" else injection


def post_enabled(config):
    post = config.get("post_readiness", {})
    mode = readiness_mode(post)
    if mode == HCR_POST_MODE:
        weight = post.get("eta_post", 0.5)
    elif mode in {POE_MODE, *CF_ATTR_POE_MODES}:
        weight = post.get("beta_post", 0.45 if mode in CF_ATTR_POE_MODES else 0.8)
    elif mode in ADDITIVE_MODES:
        weight = post.get("alpha", .15)
    else:
        weight = post.get("lambda_post", .2)
    return bool(post.get("enable", False) and weight != 0)


def pre_weight(config):
    evisd = config.algorithm.get("evisd", {})
    enabled = evisd.get("enable", False) and evisd.get("enable_teacher", True)
    return float(evisd.get("lambda", .2)) if enabled else 0.0


def teacher_enabled(config):
    evisd = config.algorithm.get("evisd", {})
    mode = evisd.get("pre_injection_mode")
    if mode == CENTERED_PRE_MODE:
        return bool(evisd.get("enable") and evisd.get("enable_teacher", True) and evisd.pre_alpha != 0)
    if mode == HCR_PRE_MODE:
        return bool(evisd.get("enable") and evisd.get("enable_teacher", True) and float(evisd.get("hcr_eta_pre", 0.25)) != 0)
    if mode == DF_FKL_PRE_MODE:
        actor = config.actor_rollout_ref.get("actor", {})
        return bool(evisd.get("enable") and evisd.get("enable_teacher", True) and actor.get("use_df_fkl_loss", False))
    return pre_weight(config) != 0


def validate_post_config(config):
    post = config.get("post_readiness", {})
    mode = readiness_mode(post)
    if post.get("enable", False) and mode not in {LEGACY_MODE, HCR_POST_MODE, POE_MODE, *CF_ATTR_POE_MODES, HINDSIGHT_NS_MODE, *ADDITIVE_MODES}:
        raise ValueError(f"Unknown post_readiness mode: {mode}")
    if not post_enabled(config):
        return
    if mode == HINDSIGHT_NS_MODE:
        if config.algorithm.adv_estimator != "grpo":
            raise ValueError(f"{mode} requires GRPO")
        if config.env.env_name != "search":
            raise ValueError(f"{mode} requires the Search environment")
        lam = float(post.get("lambda_post", 0.2))
        beta = float(post.get("beta_post", 0.45))
        clip = float(post.get("clip_post", 3.0))
        if not (math.isfinite(lam) and 0.0 <= abs(lam) < 1.0):
            raise ValueError(f"{mode} requires finite |lambda_post| < 1")
        if not (math.isfinite(beta) and beta >= 0.0 and math.isfinite(clip) and clip > 0.0):
            raise ValueError(f"{mode} requires finite beta_post >= 0 and clip_post > 0")
        nec_mode = str(post.get("hindsight_nec_mode", "dual_max"))
        if nec_mode not in HINDSIGHT_NEC_MODES:
            raise ValueError(f"{mode} requires hindsight_nec_mode in {sorted(HINDSIGHT_NEC_MODES)}, got {nec_mode!r}")
        scale_scope = str(post.get("cf_scale_scope", "global"))
        if scale_scope not in CF_SCALE_SCOPES:
            raise ValueError(f"{mode} requires cf_scale_scope in {sorted(CF_SCALE_SCOPES)}, got {scale_scope!r}")
        suf_thresh = float(post.get("hindsight_suf_thresh", 0.15))
        if not math.isfinite(suf_thresh):
            raise ValueError(f"{mode} requires finite hindsight_suf_thresh, got {suf_thresh!r}")
        use_gold = bool(post.get("hindsight_use_gold_answer", False))
        if (bool(post.get("hindsight_include_losing", False))
                or bool(post.get("hindsight_include_k1_trajs", False))
                or bool(post.get("hindsight_all_wrong_rescue", False))) and not use_gold:
            raise ValueError(f"{mode} losing/k1/all_wrong extensions require hindsight_use_gold_answer=True")
        aw_lam = float(post.get("hindsight_aw_lambda", 0.15))
        aw_min_u = float(post.get("hindsight_aw_min_u", 0.50))
        if not (math.isfinite(aw_lam) and 0.0 <= aw_lam < 1.0 and math.isfinite(aw_min_u)):
            raise ValueError(f"{mode} requires 0 <= hindsight_aw_lambda < 1 and finite hindsight_aw_min_u")
        return
    if mode in CF_ATTR_POE_MODES:
        if config.algorithm.adv_estimator != "grpo":
            raise ValueError(f"{mode} requires GRPO")
        beta = float(post.get("beta_post", 0.45))
        clip = float(post.get("clip_post", 3.0))
        if not (math.isfinite(beta) and beta >= 0.0 and math.isfinite(clip) and clip > 0.0):
            raise ValueError(f"{mode} requires finite beta_post >= 0 and clip_post > 0")
        lam = pre_weight(config) if teacher_enabled(config) else float(post.get("lambda_post", 0.2))
        if not (math.isfinite(lam) and 0.0 <= abs(lam) < 1.0):
            raise ValueError(f"{mode} requires finite |lambda| < 1")
        if config.env.env_name != "search":
            raise ValueError(f"{mode} requires the Search environment")
        center_scope = str(post.get("cf_center_scope", "uid_k"))
        if mode == CF_ATTR_POE_MODE and center_scope not in CF_CENTER_SCOPES:
            raise ValueError(f"{mode} requires cf_center_scope in {sorted(CF_CENTER_SCOPES)}, got {center_scope!r}")
        scale_scope = str(post.get("cf_scale_scope", "per_step"))
        if mode == CF_ATTR_POE_MODE and scale_scope not in CF_SCALE_SCOPES:
            raise ValueError(f"{mode} requires cf_scale_scope in {sorted(CF_SCALE_SCOPES)}, got {scale_scope!r}")
        silence_tau = float(post.get("cf_silence_gate_tau", 0.0))
        if not (math.isfinite(silence_tau) and silence_tau >= 0.0):
            raise ValueError(f"{mode} requires finite cf_silence_gate_tau >= 0, got {silence_tau!r}")
        return
    if mode == POE_MODE:
        if config.algorithm.adv_estimator != "grpo":
            raise ValueError("poe_log_ratio requires GRPO")
        beta = float(post.get("beta_post", 0.8))
        if not (math.isfinite(beta) and beta >= 0.0):
            raise ValueError("poe_log_ratio requires finite beta_post >= 0")
        lam = pre_weight(config) if teacher_enabled(config) else float(post.get("lambda_post", 0.2))
        if not (math.isfinite(lam) and 0.0 <= abs(lam) < 1.0):
            raise ValueError("poe_log_ratio requires finite |lambda| < 1")
    elif mode == HCR_POST_MODE:
        if config.algorithm.adv_estimator != "grpo":
            raise ValueError("hcr_turn_reweight requires GRPO")
        eta = float(post.get("eta_post", 0.5))
        clip = float(post.get("clip_post", 3.0))
        if not (math.isfinite(eta) and eta >= 0.0 and math.isfinite(clip) and clip > 0.0):
            raise ValueError("hcr_turn_reweight requires finite eta_post >= 0 and clip_post > 0")
    elif mode == REGIME_MODE:
        if config.algorithm.adv_estimator != "grpo":
            raise ValueError("regime_aware_additive requires GRPO")
        if not (math.isfinite(post.alpha) and post.alpha >= 0 and
                all(math.isfinite(tau) and tau > 0 for tau in (post.tau_turn1, post.tau_turn2plus))):
            raise ValueError("regime_aware_additive requires finite alpha >= 0 and positive finite scales")
        deadzone = float(post.get("k2p_neg_deadzone", 0.0))
        if not (math.isfinite(deadzone) and deadzone >= 0.0):
            raise ValueError("regime_aware_additive requires finite k2p_neg_deadzone >= 0")
        gate_mode = post.get("group_gate_mode", "all")
        if gate_mode not in {"all", "skip_all_correct", "separable_only"}:
            raise ValueError(f"Unknown post_readiness group_gate_mode: {gate_mode}")
        if post.token_scope not in {"turn_full", "action_only"}:
            raise ValueError(f"Unknown post_readiness token_scope: {post.token_scope}")
    elif mode == ADDITIVE_MODE:
        if config.algorithm.adv_estimator != "grpo" or teacher_enabled(config):
            raise ValueError("additive_pbrs requires GRPO with EviSD teacher credit disabled")
        if not (math.isfinite(post.alpha) and post.alpha >= 0 and math.isfinite(post.tau) and post.tau > 0):
            raise ValueError("additive_pbrs requires finite alpha >= 0 and finite tau > 0")
        for key, allowed in {
            "norm_mode": {"zero_preserving_clip", "group_centered"},
            "token_scope": {"turn_full", "action_only"},
            "zero_group_mode": {"keep", "mask_zero_adv"},
        }.items():
            if post[key] not in allowed:
                raise ValueError(f"Unknown post_readiness {key}: {post[key]}")
    else:
        lam = float(post.lambda_post)
        beta = float(post.beta_post)
        pre = pre_weight(config)
        if not (math.isfinite(pre) and math.isfinite(lam) and abs(pre)+abs(lam)<1):
            raise ValueError("post_readiness requires abs(lambda_pre) + abs(lambda_post) < 1")
        if not math.isfinite(beta) or beta < 0:
            raise ValueError("post_readiness beta_post must be finite and nonnegative")
    if int(post.micro_batch_size_per_gpu) < 1:
        raise ValueError("post_readiness micro_batch_size_per_gpu must be positive")
    model = config.actor_rollout_ref.model
    actor = config.actor_rollout_ref.actor
    ref = config.actor_rollout_ref.ref
    if not (config.algorithm.use_kl_in_reward or actor.use_kl_loss):
        raise ValueError("post_readiness requires the existing frozen KL reference")
    if (actor.strategy not in ("fsdp", "fsdp2") or model.get("lora_rank", 0)
            or model.get("use_fused_kernels", False)
            or actor.get("ulysses_sequence_parallel_size", 1) != 1
            or ref.get("ulysses_sequence_parallel_size", 1) != 1):
        raise ValueError("post_readiness requires unfused FSDP, sequence parallel size 1, and a standalone ref")
    if config.env.env_name != "search":
        raise ValueError("post_readiness requires the Search environment")


def _encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def _decode(tokenizer, ids, skip_special=True):
    return tokenizer.decode(ids, skip_special_tokens=skip_special, clean_up_tokenization_spaces=False)


def action_boundary(tokenizer, shell):
    if not re.fullmatch(r"\s*<think>\s*</think>\s*<", shell):
        raise ValueError("empty_think_shell must contain only empty think tags, whitespace, and a final '<'")
    shared = _encode(tokenizer, shell)
    search, answer = (_encode(tokenizer, shell+action+">") for action in ("search", "answer"))
    at = len(shared)
    if (search[:at] != shared or answer[:at] != shared or len(search)<=at or len(answer)<=at
            or search[at] == answer[at]
            or any(_decode(tokenizer, [seq[at]]) != word
                   for seq,word in ((search,"search"),(answer,"answer")))):
        raise ValueError("The shell does not end on an unambiguous search/answer token boundary")
    return shared, search[at], answer[at]


@dataclass
class Turn:
    rows: list[int]
    columns: list[int]
    scoped_columns: list[int] | None = None


@dataclass
class Trace:
    uid: str
    source: str
    attempts: int
    ids: list[int]
    boundaries: list[int]
    turns: list[Turn]


def _query_span(tokenizer, ids, columns, text, start, end):
    """Map characters to the original response IDs, including noncanonical generation BPE."""
    special = set(tokenizer.all_special_ids)
    pairs = [(tid,col) for tid,col in zip(ids,columns,strict=True) if tid not in special]
    if not pairs:
        return []
    visible_ids, visible_columns = zip(*pairs,strict=True)
    encoded = tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
    if encoded.input_ids == list(visible_ids):
        return [col for col,(a,b) in zip(visible_columns,encoded.offset_mapping,strict=True)
                if a < end and b > start and a < b]

    # A generated tokenization need not round-trip through BPE. Decoding
    # prefixes gives coordinates in the original IDs. commonprefix removes
    # temporary replacement characters from incomplete UTF-8 fragments.
    def width(k):
        return len(commonprefix((_decode(tokenizer,visible_ids[:k]),text)))

    steps = range(len(visible_ids)+1)
    first = bisect_right(steps,start,key=width)-1
    last = bisect_left(steps,end,key=width)
    if not 0 <= first < last <= len(visible_ids):
        return []
    if width(first)>start or width(last)<end:
        return []
    return list(visible_columns[first:last])


def _initial_context(tokenizer, ids):
    match = re.search(r"<think>\s*$", _decode(tokenizer,ids[-16:],skip_special=False))
    if match:
        text = _decode(tokenizer,ids,skip_special=False)
        return _encode(tokenizer,re.sub(r"<think>\s*$","",text))
    return ids


def prepare_traces(batch, tokenizer, shell, max_context, token_scope=None):
    """Reassemble search histories before scoring; keep mappings to original PPO rows."""
    shared, search_id, answer_id = action_boundary(tokenizer,shell)
    rows = batch.non_tensor_batch
    tensors = batch.batch
    responses = tensors["responses"].detach().cpu()
    masks = tensors["response_mask"].detach().cpu().bool()
    input_ids = tensors["input_ids"].detach().cpu()
    prompt_width = input_ids.shape[1]-responses.shape[1]
    prompt_mask = tensors["attention_mask"][:,:prompt_width].detach().cpu().bool()
    groups = defaultdict(lambda:defaultdict(list))
    for i,(uid,step) in enumerate(zip(rows["traj_uid"],rows["turn_step"],strict=True)):
        groups[uid][int(step)].append(i)
    capacity = len(responses)
    flags = rows.get("is_action_valid",[True]*capacity)
    feedback = rows.get("search_feedback",[""]*capacity)
    sources = rows.get("data_source",["unknown"]*capacity)
    traces = []
    for history in groups.values():
        first_row = history[min(history)][0]
        trace = Trace(str(rows["uid"][first_row]),str(sources[first_row]),0,[],[],[])
        if 0 in history:
            prompt = input_ids[first_row,:prompt_width][prompt_mask[first_row]].tolist()
            if prompt:
                context = _initial_context(tokenizer,prompt)+shared
                if len(context)<=max_context:
                    trace.ids = context
                    trace.boundaries.append(len(context)-1)
        prefix_valid = bool(trace.boundaries)
        expected_step = 0
        for step, copies in sorted(history.items()):
            i = copies[0]
            col = masks[i].nonzero(as_tuple=True)[0].tolist()
            raw = responses[i,col].tolist()
            text = _decode(tokenizer,raw)
            if step!=expected_step:
                prefix_valid = False
            expected_step = step+1
            if not SEARCH_MARKER.search(text):
                continue
            trace.attempts += 1
            if not prefix_valid:
                continue
            match = SEARCH.search(text)
            obs = feedback[i]
            obs_match = OBSERVATION.fullmatch(obs.strip()) if isinstance(obs,str) else None
            if (not flags[i] or not match or len(SEARCH_MARKER.findall(text))!=2
                    or not obs_match or not obs_match[2].strip()):
                prefix_valid = False
                continue
            query = match[1]
            before = THINK.sub("",text[:match.start()])
            if (not query.strip() or STRUCTURE.search(query) or STRUCTURE.search(before)
                    or STRUCTURE.search(text[match.end():])):
                prefix_valid = False
                continue
            lo = match.start(1)+len(query)-len(query.lstrip())
            hi = match.start(1)+len(query.rstrip())
            columns = _query_span(tokenizer,raw,col,text,lo,hi)
            scoped_columns = None
            if token_scope is not None:
                # Only generation up through the closing search tag is eligible.
                # Reject even nested observation/answer tags generated by the actor.
                if re.search(r"</?(?:documents|information|answer)\b", text, re.I):
                    prefix_valid = False
                    continue
                start = match.start() if token_scope == "action_only" else 0
                scoped_columns = _query_span(tokenizer, raw, col, text, start, match.end())
                if not scoped_columns:
                    prefix_valid = False
                    continue
            # The existing boundary already ends in '<'. Continue with the
            # exact action content and its tool observation, then another shell.
            added = _encode(tokenizer,match[0][1:])+_encode(tokenizer,"\n"+obs+"\n")+shared
            if not columns or len(trace.ids)+len(added)>max_context:
                prefix_valid = False
                continue
            trace.turns.append(Turn(copies,columns,scoped_columns))
            trace.ids.extend(added)
            trace.boundaries.append(len(trace.ids)-1)
        traces.append(trace)
    return traces,(search_id,answer_id)


def build_ref_batch(traces, tokenizer, pair, micro_batch_size):
    from verl import DataProto

    active = [t for t in traces if t.turns]
    if not active:
        return None
    width = max(len(t.ids) for t in active)
    boundary_width = max(len(t.boundaries) for t in active)
    ids = torch.full((len(active),width),tokenizer.pad_token_id,dtype=torch.long)
    mask = torch.zeros_like(ids)
    boundaries = torch.full((len(active),boundary_width),-1,dtype=torch.long)
    for row,trace in enumerate(active):
        ids[row,:len(trace.ids)] = torch.tensor(trace.ids)
        mask[row,:len(trace.ids)] = 1
        boundaries[row,:len(trace.boundaries)] = torch.tensor(trace.boundaries)
    return DataProto.from_dict(tensors={"input_ids":ids,"attention_mask":mask,"boundary_positions":boundaries},
                               meta_info={"action_ids":pair,"micro_batch_size":micro_batch_size})


@torch.no_grad()
def score_boundaries(model, input_ids, attention_mask, boundaries, pair, return_top5=False):
    """Project only row-specific boundary hidden states inside the sharded forward."""
    if getattr(model.config,"model_type",None)!="qwen2":
        raise ValueError("post_readiness currently supports Qwen2 causal language models")
    position_ids = (attention_mask.cumsum(-1)-1).clamp_min(0)
    take_row = torch.arange(len(input_ids),device=input_ids.device)[:,None]
    take_pos = boundaries.clamp_min(0)

    def select_boundaries(_module,args):
        return (args[0][take_row,take_pos],)

    hook = model.lm_head.register_forward_pre_hook(select_boundaries)
    try:
        with torch.autocast(device_type=input_ids.device.type,dtype=torch.bfloat16):
            output = model(input_ids=input_ids,attention_mask=attention_mask,position_ids=position_ids,
                           use_cache=False,output_hidden_states=False,output_attentions=False,return_dict=True)
            logits = output.logits.float()
    finally:
        hook.remove()
    if logits.shape[:2]!=boundaries.shape:
        raise RuntimeError("Ref returned an unexpected boundary projection shape")
    s,a = pair
    search,answer = logits[...,s],logits[...,a]
    norm = logits.logsumexp(-1)
    mask = boundaries>=0
    margin = (answer-search).masked_fill(~mask,0)
    probability = ((search-norm).exp()+(answer-norm).exp()).masked_fill(~mask,0)
    if return_top5:
        top, ids = logits.topk(5,dim=-1)
        return margin, probability, ids, (top-norm[...,None]).exp()
    return margin,probability


def compute_modulation(traces, scores, shape, lambda_post, beta_post):
    """Normalize once per real query-group and expand to the actor's response rows."""
    post = torch.zeros(shape,dtype=torch.float32)
    groups = defaultdict(list)
    sources = defaultdict(list)
    s0,s_next,mass,deltas,lengths,values = [],[],[],[],[],[]
    active_idx = 0
    for trace in traces:
        sources[trace.source].append(trace.attempts)
        if not trace.turns:
            continue
        if scores is None:
            raise ValueError("Post-readiness scores missing for valid trajectories")
        width = len(trace.boundaries)
        states = scores["readiness"][active_idx,:width].tolist()
        probs = scores["boundary_prob"][active_idx,:width].tolist()
        active_idx += 1
        used = set()
        for k,turn in enumerate(trace.turns,1):
            if not all(math.isfinite(x) for x in (states[k-1],states[k],probs[k-1],probs[k])):
                continue
            delta = states[k]-states[k-1]
            groups[trace.uid].append((turn,delta))
            deltas.append(delta)
            s_next.append(states[k])
            lengths.append(len(turn.columns))
            used.update((k-1,k))
        if used:
            if 0 in used:
                s0.append(states[0])
            mass.extend(probs[k] for k in sorted(used))
    if scores is not None and active_idx!=len(scores["readiness"]):
        raise ValueError("Ref score count differs from the reconstructed trajectory count")
    for turns in groups.values():
        d = np.array([v for _,v in turns],dtype=np.float64)
        std = d.std()
        z = (d-d.mean())/(std+GROUP_EPS) if len(d)>=2 and std>GROUP_EPS else np.zeros_like(d)
        mods = lambda_post*np.tanh(beta_post*z)
        for (turn,_),v in zip(turns,mods,strict=True):
            values.append(abs(v))
            for row in turn.rows:
                post[row,turn.columns] = float(v)

    def mean(x):
        return float(np.mean(x)) if len(x) else 0.0

    attempts = [t.attempts for t in traces]
    stats = {"delta_mean":mean(deltas),"delta_std":float(np.std(deltas)) if deltas else 0.,
             "s0_mean":mean(s0),"sk_mean":mean(s_next),"mod_abs_mean":mean(values),
             "valid_turn_ratio":len(deltas)/max(sum(attempts),1),"boundary_prob_sum_mean":mean(mass),
             "avg_turns":mean(attempts),"search_token_len_mean":mean(lengths),
             "valid_turns":len(deltas),"attempted_turns":sum(attempts)}
    stats.update({f"avg_turns/{source}":mean(x) for source,x in sources.items()})
    return post,{f"post_readiness/{k}":v for k,v in stats.items()}


def apply_post_readiness(base_advantages, pre_advantages, modulation=None):
    if modulation is None:
        return pre_advantages
    mod = modulation.to(device=pre_advantages.device,dtype=pre_advantages.dtype)
    base = torch.nan_to_num(base_advantages,nan=0.0,posinf=0.0,neginf=0.0)
    candidate = pre_advantages+base.abs()*mod
    # The bound ensures preservation in real arithmetic. Guard rounding,
    # overflow and subnormals without altering any unmodulated token.
    safe = torch.isfinite(candidate)&(candidate.sign()==base.sign())
    pre_safe = torch.isfinite(pre_advantages)&(pre_advantages.sign()==base.sign())
    fallback = torch.where(pre_safe,pre_advantages,base)
    return torch.where((mod!=0)&safe,candidate,fallback)


def compute_additive_bonus(traces, scores, shape, post):
    """Assign one raw-potential increment to each eligible search step."""
    active = [trace for trace in traces if trace.turns]
    if scores is None and active or scores is not None and len(scores["readiness"]) != len(active):
        raise ValueError("Ref score count differs from the reconstructed trajectory count")
    bonus = torch.zeros(shape, dtype=torch.float32)
    grouped = defaultdict(list)
    deltas = []
    for index, trace in enumerate(active):
        margins = scores["readiness"][index, :len(trace.boundaries)].tolist()
        for k, turn in enumerate(trace.turns, 1):
            delta = margins[k] - margins[k - 1]
            if math.isfinite(delta):
                grouped[trace.uid].append((turn, delta))
                deltas.append(delta)
    clipped = []
    for turns in grouped.values():
        d = np.array([delta for _, delta in turns], dtype=np.float64)
        if post.norm_mode == "group_centered":
            d -= d.mean()
        scaled = np.clip(d / post.tau, -1, 1)
        clipped.extend(scaled)
        for (turn, _), value in zip(turns, scaled, strict=True):
            for row in turn.rows:
                bonus[row, turn.scoped_columns] = float(post.alpha * value)

    def mean(values):
        return float(np.mean(values)) if len(values) else 0.0

    return bonus, {
        "readiness/delta_s_mean": mean(deltas),
        "readiness/delta_s_abs_mean": mean(np.abs(deltas)),
        "readiness/clip_sat_ratio": mean(np.abs(clipped) >= 1),
        "readiness/bonus_abs_mean": post.alpha * mean(np.abs(clipped)),
        "readiness/avg_search_turns_nq": mean([t.attempts for t in traces if t.source == "nq"]),
        "readiness/avg_search_turns_hotpot": mean([t.attempts for t in traces if t.source == "hotpotqa"]),
    }


def apply_additive_bonus(advantages, bonus, zero_group_mode):
    bonus = bonus.to(device=advantages.device, dtype=advantages.dtype)
    eligible = bonus != 0
    if zero_group_mode == "mask_zero_adv":
        eligible &= advantages != 0
    return torch.where(eligible, advantages + bonus, advantages)


def compute_regime_bonus(traces, scores, shape, post):
    """Center first-search margins per question and use raw later-search differences."""
    active = [trace for trace in traces if trace.turns]
    score_count = 0 if scores is None else len(scores["readiness"])
    if score_count != len(active):
        raise ValueError("Ref score count differs from the reconstructed trajectory count")
    enable_k1 = bool(post.get("enable_k1", True)) if hasattr(post, "get") else bool(getattr(post, "enable_k1", True))
    deadzone = float(post.get("k2p_neg_deadzone", 0.0)) if hasattr(post, "get") else float(getattr(post, "k2p_neg_deadzone", 0.0))
    bonus = torch.zeros(shape, dtype=torch.float32)
    first_groups = defaultdict(list)
    later_scores = defaultdict(list)
    later_bonuses = defaultdict(list)
    later_in_deadzone = defaultdict(list)
    first_centered, first_clipped, later_clipped = [], [], []
    valid_turns = 0

    def assign(turn, coefficient):
        if coefficient == 0.0:
            return
        for row in turn.rows:
            bonus[row, turn.scoped_columns] = float(post.alpha * coefficient)

    for trace, margins in zip(active, () if scores is None else scores["readiness"], strict=True):
        values = margins[:len(trace.boundaries)].tolist()
        if math.isfinite(values[1]):
            valid_turns += 1
            first_groups[trace.uid].append((trace.turns[0], values[1]))
        for k, turn in enumerate(trace.turns[1:], 2):
            delta = values[k] - values[k - 1]
            if not math.isfinite(delta):
                continue
            valid_turns += 1
            if delta > 0.0:
                clipped = float(np.clip(delta / post.tau_turn2plus, 0.0, 1.0))
                in_dz = 0.0
            elif delta < -deadzone:
                clipped = float(np.clip((delta + deadzone) / post.tau_turn2plus, -1.0, 0.0))
                in_dz = 0.0
            else:
                clipped = 0.0
                in_dz = 1.0 if deadzone > 0.0 and delta < 0.0 else 0.0
            assign(turn, clipped)
            later_scores[trace.source].append(delta)
            later_bonuses[trace.source].append(post.alpha * clipped)
            later_in_deadzone[trace.source].append(in_dz)
            later_clipped.append(clipped)
    for group in first_groups.values():
        margins = np.array([s1 for _, s1 in group], dtype=np.float64)
        centered = margins - margins.mean()
        clipped = np.clip(centered / post.tau_turn1, -1, 1)
        first_centered.extend(centered)
        first_clipped.extend(clipped if enable_k1 else np.zeros_like(clipped))
        if enable_k1:
            for (turn, _), value in zip(group, clipped, strict=True):
                assign(turn, value)

    def mean(values):
        return float(np.mean(values)) if len(values) else 0.0

    attempted = sum(t.attempts for t in traces)
    stats = {
        "valid_turn_ratio": valid_turns / max(attempted, 1),
        "valid_turns": float(valid_turns),
        "attempted_turns": float(attempted),
        "k1_raw_abs_mean": mean(np.abs(first_centered)),
        "k1_bonus_mean": post.alpha * mean(first_clipped),
        "k1_clip_sat_ratio": mean(np.abs(first_clipped) >= 1),
        "k2p_clip_sat_ratio": mean(np.abs(later_clipped) >= 1),
    }
    for source, label in (("nq", "nq"), ("hotpotqa", "hotpot")):
        stats[f"k2p_delta_mean_{label}"] = mean(later_scores[source])
        stats[f"k2p_bonus_mean_{label}"] = mean(later_bonuses[source])
        stats[f"k2p_deadzone_ratio_{label}"] = mean(later_in_deadzone[source])
        stats[f"avg_search_turns_{label}"] = mean([t.attempts for t in traces if t.source == source])
    return bonus, {f"post_readiness/{key}": value for key, value in stats.items()}


def regime_group_gate_and_metrics(batch, base_advantages, bonus, group_gate_mode="all"):
    """Optionally zero out regime post-readiness bonus on all-correct or zero-adv groups."""
    uids = batch.non_tensor_batch["uid"]
    outcomes = batch.non_tensor_batch.get("episode_rewards")
    group_outcomes = defaultdict(list)
    if outcomes is not None:
        for uid, r in zip(uids, outcomes, strict=True):
            group_outcomes[uid].append(float(r) > 0.0)
        all_correct_uids = {uid for uid, flags in group_outcomes.items() if flags and all(flags)}
        all_wrong_uids = {uid for uid, flags in group_outcomes.items() if flags and not any(flags)}
        n_groups = max(len(group_outcomes), 1)
    else:
        all_correct_uids, all_wrong_uids, n_groups = set(), set(), max(len(set(uids)), 1)

    metrics = {
        "post_readiness/all_correct_group_ratio": len(all_correct_uids) / n_groups,
        "post_readiness/all_wrong_group_ratio": len(all_wrong_uids) / n_groups,
    }
    if group_gate_mode == "all":
        return bonus, metrics
    if group_gate_mode == "skip_all_correct":
        if not all_correct_uids:
            return bonus, metrics
        keep = torch.tensor([uid not in all_correct_uids for uid in uids], dtype=torch.bool, device=bonus.device)
        return bonus * keep[:, None].to(dtype=bonus.dtype), metrics
    if group_gate_mode == "separable_only":
        keep = (base_advantages != 0).any(dim=-1).to(device=bonus.device)
        return bonus * keep[:, None].to(dtype=bonus.dtype), metrics
    raise ValueError(f"Unknown post_readiness group_gate_mode: {group_gate_mode}")


def zero_adv_group_ratio(batch, advantages):
    uids = batch.non_tensor_batch["uid"]
    active = (advantages != 0).any(dim=-1).tolist()
    nonzero = {uid for uid, valid in zip(uids, active, strict=True) if valid}
    unique = set(uids)
    return len(unique - nonzero) / max(len(unique), 1)


def zero_outcome_group_ratio(batch, advantages):
    """Count question groups whose episode outcomes are all correct or all incorrect."""
    outcomes = batch.non_tensor_batch.get("episode_rewards")
    signals = ((outcomes > 0) if outcomes is not None
               else (advantages != 0).any(dim=-1).cpu().numpy())
    groups = defaultdict(set)
    for uid, value in zip(batch.non_tensor_batch["uid"], signals, strict=True):
        groups[uid].add(bool(value))
    # With no outcome annotations, a zero-advantage group has only False rows.
    if outcomes is None:
        return sum(values == {False} for values in groups.values()) / max(len(groups), 1)
    return sum(len(values) == 1 for values in groups.values()) / max(len(groups), 1)


def compute_hcr_turn_weights(traces, scores, base_advantages, response_mask, post):
    """
    Hierarchical Credit Redistribution (macro / inter-rollout turn level).

    Redistributes step-k credit across rollouts of the same question and same outcome sign
    via sign-aligned self-normalized importance weights over the ex-post readiness gain:
        w_turn[i, k] = exp(s_i * eta_post * clip(dS_{i,k} / sigma_k, -c, c)) / mean_{j in G^s_{uid,k}}(...)
    Strictly conserves total credit per (uid, k, sign) group and preserves sign everywhere.
    """
    active = [trace for trace in traces if trace.turns]
    score_count = 0 if scores is None else len(scores["readiness"])
    if score_count != len(active):
        raise ValueError("Ref score count differs from the reconstructed trajectory count")

    eta_post = float(post.get("eta_post", 0.5)) if hasattr(post, "get") else float(getattr(post, "eta_post", 0.5))
    clip_post = float(post.get("clip_post", 3.0)) if hasattr(post, "get") else float(getattr(post, "clip_post", 3.0))

    weights = torch.ones_like(base_advantages, dtype=torch.float32, device="cpu")
    adv_cpu = torch.nan_to_num(base_advantages.detach().cpu().float(), nan=0.0, posinf=0.0, neginf=0.0)
    mask_cpu = response_mask.detach().cpu().bool()

    step_deltas = defaultdict(list)
    all_deltas = []
    grouped = defaultdict(list)
    sources = defaultdict(list)
    s0, s_next, masses = [], [], []
    valid_turns = 0

    for trace in traces:
        sources[trace.source].append(trace.attempts)

    for trace, margins, probs in zip(
        active,
        () if scores is None else scores["readiness"],
        () if scores is None else scores["boundary_prob"],
        strict=True,
    ):
        width = len(trace.boundaries)
        states = margins[:width].tolist()
        bprobs = probs[:width].tolist()
        used = set()
        for k, turn in enumerate(trace.turns, 1):
            if not all(math.isfinite(x) for x in (states[k - 1], states[k], bprobs[k - 1], bprobs[k])):
                continue
            delta = states[k] - states[k - 1]
            valid_turns += 1
            step_deltas[k].append(delta)
            all_deltas.append(delta)
            s_next.append(states[k])
            used.update((k - 1, k))

            row0 = turn.rows[0]
            row_mask = mask_cpu[row0]
            if row_mask.any():
                adv_val = float(adv_cpu[row0][row_mask].mean().item())
            else:
                adv_val = float(adv_cpu[row0].mean().item())
            sign = 1 if adv_val > 0.0 else (-1 if adv_val < 0.0 else 0)
            if sign != 0:
                grouped[(trace.uid, k, sign)].append((turn, delta))
        if used:
            if 0 in used:
                s0.append(states[0])
            masses.extend(bprobs[idx] for idx in sorted(used))

    global_std = float(np.std(all_deltas)) if len(all_deltas) >= 2 else 1.0
    if not math.isfinite(global_std) or global_std <= GROUP_EPS:
        global_std = 1.0
    step_sigma = {}
    for k, vals in step_deltas.items():
        sd = float(np.std(vals)) if len(vals) >= 2 else global_std
        step_sigma[k] = sd if (math.isfinite(sd) and sd > GROUP_EPS) else global_std

    assigned_weights = []
    active_groups = 0
    for (_, k, sign), items in grouped.items():
        if len(items) < 2:
            continue
        active_groups += 1
        d = np.array([delta for _, delta in items], dtype=np.float64)
        z = np.clip((d - d.mean()) / step_sigma[k], -clip_post, clip_post)
        logits = sign * eta_post * z
        logits = logits - logits.max()
        exps = np.exp(logits)
        ws = exps / max(float(exps.mean()), 1e-12)
        for (turn, _), w in zip(items, ws, strict=True):
            wf = float(w)
            assigned_weights.append(wf)
            for row in turn.rows:
                weights[row, turn.columns] = wf

    def mean(vals):
        return float(np.mean(vals)) if len(vals) else 0.0

    attempts = [t.attempts for t in traces]
    stats = {
        "valid_turn_ratio": valid_turns / max(sum(attempts), 1),
        "valid_turns": float(valid_turns),
        "attempted_turns": float(sum(attempts)),
        "s0_mean": mean(s0),
        "sk_mean": mean(s_next),
        "boundary_prob_sum_mean": mean(masses),
        "avg_turns": mean(attempts),
        "hcr_w_turn_std": float(np.std(assigned_weights)) if assigned_weights else 0.0,
        "hcr_w_turn_max": float(np.max(assigned_weights)) if assigned_weights else 1.0,
        "hcr_w_turn_min": float(np.min(assigned_weights)) if assigned_weights else 1.0,
        "hcr_active_group_ratio": active_groups / max(len(grouped), 1),
        "hcr_sigma_k1": float(step_sigma.get(1, 0.0)),
        "hcr_sigma_k2": float(step_sigma.get(2, 0.0)),
        "hcr_eta_post": eta_post,
    }
    stats.update({f"avg_turns/{source}": mean(vals) for source, vals in sources.items()})
    return weights, {f"post_readiness/{k}": v for k, v in stats.items()}


def apply_hcr_post_reweight(advantages, weights):
    if weights is None:
        return advantages
    w = weights.to(device=advantages.device, dtype=advantages.dtype)
    return torch.nan_to_num(advantages * w, nan=0.0, posinf=0.0, neginf=0.0)


def compute_poe_log_odds(traces, scores, shape, beta_post):
    """
    Compute step-aligned, batch-scaled ex-post readiness log-Bayes factor:
        I_post[i, k] = beta_post * (dS_{i,k} - mean_{uid,k}(dS)) / (sigma_k + eps)
    Normalized over the FULL (uid, k) question-step group (no sign splitting, no cross-turn pooling)
    for direct log-space fusion inside a single bounded tanh with ex-ante frontier log-ratios.
    """
    active = [trace for trace in traces if trace.turns]
    score_count = 0 if scores is None else len(scores["readiness"])
    if score_count != len(active):
        raise ValueError("Ref score count differs from the reconstructed trajectory count")

    log_odds = torch.zeros(shape, dtype=torch.float32)
    step_deltas = defaultdict(list)
    all_deltas = []
    grouped = defaultdict(list)
    sources = defaultdict(list)
    s0, s_next, masses, lengths = [], [], [], []
    valid_turns = 0

    for trace in traces:
        sources[trace.source].append(trace.attempts)

    for trace, margins, probs in zip(
        active,
        () if scores is None else scores["readiness"],
        () if scores is None else scores["boundary_prob"],
        strict=True,
    ):
        width = len(trace.boundaries)
        states = margins[:width].tolist()
        bprobs = probs[:width].tolist()
        used = set()
        for k, turn in enumerate(trace.turns, 1):
            if not all(math.isfinite(x) for x in (states[k - 1], states[k], bprobs[k - 1], bprobs[k])):
                continue
            delta = states[k] - states[k - 1]
            valid_turns += 1
            step_deltas[k].append(delta)
            all_deltas.append(delta)
            s_next.append(states[k])
            lengths.append(len(turn.columns))
            used.update((k - 1, k))
            grouped[(trace.uid, k)].append((turn, delta))
        if used:
            if 0 in used:
                s0.append(states[0])
            masses.extend(bprobs[idx] for idx in sorted(used))

    global_std = float(np.std(all_deltas)) if len(all_deltas) >= 2 else 1.0
    if not math.isfinite(global_std) or global_std <= GROUP_EPS:
        global_std = 1.0
    step_sigma = {}
    for k, vals in step_deltas.items():
        sd = float(np.std(vals)) if len(vals) >= 2 else global_std
        step_sigma[k] = sd if (math.isfinite(sd) and sd > GROUP_EPS) else global_std

    z_abs_all = []
    i_abs_all = []
    active_groups = 0
    for (_, k), items in grouped.items():
        if len(items) < 2:
            continue
        active_groups += 1
        d = np.array([delta for _, delta in items], dtype=np.float64)
        z = (d - d.mean()) / (step_sigma[k] + GROUP_EPS)
        vals = float(beta_post) * z
        for (turn, _), zv, iv in zip(items, z, vals, strict=True):
            z_abs_all.append(abs(float(zv)))
            i_abs_all.append(abs(float(iv)))
            for row in turn.rows:
                log_odds[row, turn.columns] = float(iv)

    def mean(xs):
        return float(np.mean(xs)) if len(xs) else 0.0

    attempts = [t.attempts for t in traces]
    stats = {
        "valid_turn_ratio": valid_turns / max(sum(attempts), 1),
        "valid_turns": float(valid_turns),
        "attempted_turns": float(sum(attempts)),
        "s0_mean": mean(s0),
        "sk_mean": mean(s_next),
        "boundary_prob_sum_mean": mean(masses),
        "avg_turns": mean(attempts),
        "search_token_len_mean": mean(lengths),
        "poe_z_abs_mean": mean(z_abs_all),
        "poe_i_post_abs_mean": mean(i_abs_all),
        "poe_active_group_ratio": active_groups / max(len(grouped), 1),
        "poe_sigma_k1": float(step_sigma.get(1, 0.0)),
        "poe_sigma_k2": float(step_sigma.get(2, 0.0)),
        "poe_beta_post": float(beta_post),
    }
    stats.update({f"avg_turns/{source}": mean(vals) for source, vals in sources.items()})
    return log_odds, {f"post_readiness/{k}": v for k, v in stats.items()}


@dataclass
class CounterfactualPair:
    uid: str
    source: str
    search_k: int
    search_rows: list[int]
    search_columns: list[int]
    next_row: int
    ablated_prompt_ids: list[int]
    traj_uid: str = ""
    obs_key: str = ""
    factual_prompt_ids: list[int] | None = None
    direct_action_ids: list[int] | None = None


def _ablate_last_observation(prompt_text: str) -> str | None:
    """Replace the most recent <documents>...</documents> (or <information>) block with empty tags."""
    matches = list(OBSERVATION.finditer(prompt_text))
    if not matches:
        return None
    last = matches[-1]
    tag = last.group(1)
    if not last.group(2).strip():
        return None
    return prompt_text[:last.start()] + f"<{tag}></{tag}>" + prompt_text[last.end():]


def _row_has_supporting_evidence(batch, row_idx: int, privilege_stats=None) -> bool:
    """Return True if row_idx has gold supporting-fact evidence annotations (handled by ex-ante Frontier)."""
    if privilege_stats is not None and row_idx < len(privilege_stats):
        sel = privilege_stats[row_idx]
        if sel is not None:
            return bool(getattr(sel, "has_evidence", False))
    metadata = batch.non_tensor_batch.get("metadata", None)
    if metadata is None or row_idx >= len(metadata):
        return False
    return bool(supporting_sentences(metadata[row_idx]))


def prepare_counterfactual_pairs(
    batch,
    tokenizer,
    enable_k1: bool = True,
    direct_action: bool = False,
    unannotated_only: bool = False,
    privilege_stats=None,
):
    """Identify valid (search turn k -> immediate next turn k+1) pairs and ablate o_k from turn k+1.

    When direct_action=True, turn k+1's <think>...</think> reasoning is replaced with an empty shell
    (`<think>\n\n</think>\n`) and only the pure `<search>...</search>` or `<answer>...</answer>` span
    is extracted for factual vs counterfactual scoring (eliminating both think d-separation and
    think-copying novelty hacking).
    When unannotated_only=True, search turns with gold supporting-fact evidence annotations are skipped
    so ex-ante Dynamic Frontier and ex-post CF Attribution operate on strictly complementary regimes.
    """
    rows = batch.non_tensor_batch
    tensors = batch.batch
    responses = tensors["responses"].detach().cpu()
    masks = tensors["response_mask"].detach().cpu().bool()
    input_ids = tensors["input_ids"].detach().cpu()
    prompt_width = input_ids.shape[1] - responses.shape[1]
    prompt_mask = tensors["attention_mask"][:, :prompt_width].detach().cpu().bool()

    groups = defaultdict(lambda: defaultdict(list))
    for i, (tuid, step) in enumerate(zip(rows["traj_uid"], rows["turn_step"], strict=True)):
        groups[tuid][int(step)].append(i)

    capacity = len(responses)
    flags = rows.get("is_action_valid", [True] * capacity)
    feedback = rows.get("search_feedback", [""] * capacity)
    sources = rows.get("data_source", ["unknown"] * capacity)

    pairs: list[CounterfactualPair] = []
    attempted_turns = 0
    source_attempts = defaultdict(list)

    for tuid, history in groups.items():
        first_row = history[min(history)][0]
        uid = str(rows["uid"][first_row])
        traj_uid = str(tuid)
        source = str(sources[first_row])
        sorted_steps = sorted(history.items())
        traj_attempts = 0
        search_k = 0
        for step, copies in sorted_steps:
            i = copies[0]
            col = masks[i].nonzero(as_tuple=True)[0].tolist()
            if not col:
                continue
            raw = responses[i, col].tolist()
            text = _decode(tokenizer, raw)
            if not SEARCH_MARKER.search(text):
                continue
            traj_attempts += 1
            skip_annotated = unannotated_only and _row_has_supporting_evidence(batch, i, privilege_stats)
            if not skip_annotated and (enable_k1 or traj_attempts >= 2):
                attempted_turns += 1

            match = SEARCH.search(text)
            obs = feedback[i]
            obs_match = OBSERVATION.fullmatch(obs.strip()) if isinstance(obs, str) else None
            if (not flags[i] or not match or len(SEARCH_MARKER.findall(text)) != 2
                    or not obs_match or not obs_match[2].strip()):
                continue
            query = match[1]
            before = THINK.sub("", text[:match.start()])
            if (not query.strip() or STRUCTURE.search(query) or STRUCTURE.search(before)
                    or STRUCTURE.search(text[match.end():])):
                continue
            lo = match.start(1) + len(query) - len(query.lstrip())
            hi = match.start(1) + len(query.rstrip())
            columns = _query_span(tokenizer, raw, col, text, lo, hi)
            if not columns:
                continue

            search_k += 1
            if skip_annotated:
                continue
            if not enable_k1 and search_k == 1:
                continue
            next_copies = history.get(step + 1)
            if not next_copies:
                continue
            next_row = next_copies[0]
            if not masks[next_row].any():
                continue

            valid_prompt_ids = input_ids[next_row, :prompt_width][prompt_mask[next_row]]
            if len(valid_prompt_ids) == 0:
                continue
            prompt_text = tokenizer.decode(valid_prompt_ids.tolist(), skip_special_tokens=False)
            ablated_text = _ablate_last_observation(prompt_text)
            if ablated_text is None:
                continue
            factual_ids = None
            direct_action_ids = None
            if direct_action:
                next_cols = masks[next_row].nonzero(as_tuple=True)[0].tolist()
                if not next_cols:
                    continue
                next_text = _decode(tokenizer, responses[next_row, next_cols].tolist())
                act_matches = list(ACTION_SPAN.finditer(next_text))
                if len(act_matches) != 1:
                    continue
                action_text = act_matches[0].group(0)
                direct_action_ids = tokenizer.encode(action_text, add_special_tokens=False)
                if not direct_action_ids or len(direct_action_ids) > responses.shape[1]:
                    continue
                factual_ids = tokenizer.encode(prompt_text + DIRECT_ACT_SHELL, add_special_tokens=False)
                ablated_ids = tokenizer.encode(ablated_text + DIRECT_ACT_SHELL, add_special_tokens=False)
                if not factual_ids or not ablated_ids:
                    continue
                if len(factual_ids) > prompt_width:
                    factual_ids = factual_ids[-prompt_width:]
                if len(ablated_ids) > prompt_width:
                    ablated_ids = ablated_ids[-prompt_width:]
            else:
                ablated_ids = tokenizer.encode(ablated_text, add_special_tokens=False)
                if not ablated_ids:
                    continue
                if len(ablated_ids) > prompt_width:
                    ablated_ids = ablated_ids[-prompt_width:]
            obs_key = " ".join(obs_match[2].split())
            pairs.append(
                CounterfactualPair(
                    uid=uid,
                    source=source,
                    search_k=search_k,
                    search_rows=list(copies),
                    search_columns=columns,
                    next_row=next_row,
                    ablated_prompt_ids=ablated_ids,
                    traj_uid=traj_uid,
                    obs_key=obs_key,
                    factual_prompt_ids=factual_ids,
                    direct_action_ids=direct_action_ids,
                )
            )
        source_attempts[source].append(traj_attempts)

    return pairs, attempted_turns, source_attempts


def build_counterfactual_batch(
    batch,
    pairs: list[CounterfactualPair],
    tokenizer,
    direct_action: bool = False,
):
    """Pack counterfactual (and factual, when direct_action=True) rows for actor log-prob scoring."""
    from verl import DataProto
    from verl.utils.model import compute_position_id_with_mask

    if not pairs:
        return None

    tensors = batch.batch
    responses = tensors["responses"]
    orig_attn = tensors["attention_mask"]
    response_length = responses.size(1)
    prompt_width = tensors["input_ids"].size(1) - response_length
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    cf_input_ids = []
    cf_attention_mask = []
    cf_position_ids = []
    cf_responses = []

    def _append_row(prompt_token_ids: list[int], resp_ids: torch.Tensor, resp_mask: torch.Tensor):
        p_ids = torch.tensor(prompt_token_ids, dtype=torch.long)
        actual_len = p_ids.numel()
        pad_len = prompt_width - actual_len
        if pad_len > 0:
            p_ids = torch.cat([torch.full((pad_len,), pad_id, dtype=torch.long), p_ids])
            p_mask = torch.cat([torch.zeros(pad_len, dtype=torch.long), torch.ones(actual_len, dtype=torch.long)])
        else:
            p_mask = torch.ones(actual_len, dtype=torch.long)
        full_ids = torch.cat([p_ids, resp_ids])
        full_mask = torch.cat([p_mask, resp_mask])
        pos_ids = compute_position_id_with_mask(full_mask.unsqueeze(0))[0]
        cf_input_ids.append(full_ids)
        cf_attention_mask.append(full_mask)
        cf_position_ids.append(pos_ids)
        cf_responses.append(resp_ids)

    for pair in pairs:
        if direct_action:
            if pair.factual_prompt_ids is None or pair.direct_action_ids is None:
                raise ValueError("direct_action=True requires factual_prompt_ids and direct_action_ids on every pair")
            act_ids = torch.tensor(pair.direct_action_ids, dtype=torch.long)
            act_len = act_ids.numel()
            r_pad = response_length - act_len
            if r_pad > 0:
                resp_ids = torch.cat([act_ids, torch.full((r_pad,), pad_id, dtype=torch.long)])
                resp_mask = torch.cat([torch.ones(act_len, dtype=torch.long), torch.zeros(r_pad, dtype=torch.long)])
            else:
                resp_ids = act_ids[:response_length]
                resp_mask = torch.ones(response_length, dtype=torch.long)
            # Row 2*idx: factual direct-action; Row 2*idx + 1: counterfactual direct-action
            _append_row(pair.factual_prompt_ids, resp_ids, resp_mask)
            _append_row(pair.ablated_prompt_ids, resp_ids, resp_mask)
        else:
            resp_ids = responses[pair.next_row].detach().cpu()
            resp_mask = orig_attn[pair.next_row, -response_length:].detach().cpu().to(dtype=torch.long)
            _append_row(pair.ablated_prompt_ids, resp_ids, resp_mask)

    return DataProto.from_dict(
        tensors={
            "input_ids": torch.stack(cf_input_ids),
            "attention_mask": torch.stack(cf_attention_mask),
            "position_ids": torch.stack(cf_position_ids),
            "responses": torch.stack(cf_responses),
        }
    )


def compute_cf_attr_log_odds(
    batch,
    pairs: list[CounterfactualPair],
    cf_log_probs: torch.Tensor | None,
    attempted_turns: int,
    source_attempts: dict[str, list[int]],
    beta_post: float,
    clip_post: float = 3.0,
    enable_k1: bool = True,
    dedup_doc_u: bool = False,
    direct_action: bool = False,
    center_scope: str = "uid_k",
    advantages: torch.Tensor | None = None,
    scale_scope: str = "per_step",
):
    """Compute step-aligned ex-post counterfactual tool attribution log-odds:
        U_{i,k} = mean_{t} (log pi(target_t | h_{k+1}) - log pi(target_t | h_{k+1}^{without o_k}))
        where target is full y_{k+1} (direct_action=False) or pure <search>/<answer> action after empty
        think shell (direct_action=True).
        If dedup_doc_u=True, raw U_{i,k} values sharing the exact same retrieved document o_k within each
        centering group are averaged first to eliminate downstream sampling variance between identical retrievals.
        center_scope controls the centering group:
          - "uid_k": mixed group (uid, k) (legacy; when combined with sign(A_i), yields Cov(sign(A), U) > 0 bias)
          - "uid_k_outcome": within-outcome subgroup (uid, k, sign(A_i)), ensuring E[sign(A_i) * I_post | uid, k] = 0
          - "uid_k_pos_only": winning-outcome subgroup (uid, k, A_i > 0) only; A_i <= 0 rollouts get strictly 0.0
        scale_scope controls the normalization denominator:
          - "per_step": batch-wide std per search step k (step_sigma[k])
          - "global": single batch-wide std across all retained turns (prevents amplifying low-utility late turns)
        I_post[i,k] = beta_post * clip((U_eff_{i,k} - mean_group(U_eff)) / (sigma + eps), -clip_post, clip_post)
    """
    if center_scope not in CF_CENTER_SCOPES:
        raise ValueError(f"Unknown cf_center_scope: {center_scope!r}")
    if scale_scope not in CF_SCALE_SCOPES:
        raise ValueError(f"Unknown cf_scale_scope: {scale_scope!r}")
    if center_scope != "uid_k" and advantages is None:
        raise ValueError(f"cf_center_scope={center_scope!r} requires GRPO advantages tensor")

    shape = batch.batch["response_mask"].shape
    log_odds = torch.zeros(shape, dtype=torch.float32)

    expected_rows = (2 * len(pairs)) if direct_action else len(pairs)
    if pairs and (cf_log_probs is None or len(cf_log_probs) != expected_rows):
        raise ValueError(
            f"Counterfactual log-prob count ({0 if cf_log_probs is None else len(cf_log_probs)}) "
            f"differs from expected row count ({expected_rows})"
        )

    old_lp = batch.batch["old_log_probs"].detach().cpu().float()
    resp_mask = batch.batch["response_mask"].detach().cpu().bool()
    cf_lp = cf_log_probs.detach().cpu().float() if cf_log_probs is not None else None
    adv_cpu = advantages.detach().cpu().float() if advantages is not None else None

    raw_grouped = defaultdict(list)
    seen_uid_k = set()
    raw_all_utils = []
    lengths = []
    direct_act_lens = []

    for idx, pair in enumerate(pairs):
        if not enable_k1 and pair.search_k == 1:
            continue
        if direct_action:
            if not pair.direct_action_ids:
                continue
            act_len = min(len(pair.direct_action_ids), shape[1])
            if act_len <= 0:
                continue
            diff = cf_lp[2 * idx, :act_len] - cf_lp[2 * idx + 1, :act_len]
            direct_act_lens.append(act_len)
        else:
            m = resp_mask[pair.next_row]
            if not m.any():
                continue
            diff = old_lp[pair.next_row][m] - cf_lp[idx][m]
        if not torch.isfinite(diff).all():
            continue
        u = float(diff.mean().item())
        raw_all_utils.append(u)
        lengths.append(len(pair.search_columns))
        seen_uid_k.add((pair.uid, pair.search_k))

        outcome_sign = 0
        if adv_cpu is not None and pair.search_rows and pair.search_columns:
            adv_val = float(adv_cpu[pair.search_rows[0], pair.search_columns[0]].item())
            if math.isfinite(adv_val) and abs(adv_val) > GROUP_EPS:
                outcome_sign = 1 if adv_val > 0.0 else -1

        if center_scope == "uid_k":
            group_key = (pair.uid, pair.search_k, 0)
        elif center_scope == "uid_k_outcome":
            if outcome_sign == 0:
                continue
            group_key = (pair.uid, pair.search_k, outcome_sign)
        else:  # "uid_k_pos_only"
            if outcome_sign <= 0:
                continue
            group_key = (pair.uid, pair.search_k, 1)
        raw_grouped[group_key].append((pair, u, outcome_sign))

    # Optional same-document pooling within each centering group to remove downstream sampling noise
    grouped = {}
    step_utils = defaultdict(list)
    all_utils = []
    same_doc_groups = 0
    contrast_groups = 0
    multi_item_groups = 0
    for key, items in raw_grouped.items():
        _, k, _ = key
        if dedup_doc_u and len(items) >= 2:
            doc_buckets = defaultdict(list)
            for idx_item, (pair, u, _) in enumerate(items):
                dkey = pair.obs_key if pair.obs_key else f"__unique_{idx_item}"
                doc_buckets[dkey].append(u)
            doc_means = {dk: float(np.mean(vs)) for dk, vs in doc_buckets.items()}
            pooled_items = []
            for idx_item, (pair, _, osign) in enumerate(items):
                dkey = pair.obs_key if pair.obs_key else f"__unique_{idx_item}"
                u_eff = doc_means[dkey]
                pooled_items.append((pair, u_eff, osign))
                step_utils[k].append(u_eff)
                all_utils.append(u_eff)
            grouped[key] = pooled_items
            multi_item_groups += 1
            if len(doc_buckets) == 1:
                same_doc_groups += 1
            else:
                contrast_groups += 1
        else:
            grouped[key] = items
            if len(items) >= 2:
                multi_item_groups += 1
                contrast_groups += 1
            for _, u, _ in items:
                step_utils[k].append(u)
                all_utils.append(u)

    global_std = float(np.std(all_utils)) if len(all_utils) >= 2 else 1.0
    if not math.isfinite(global_std) or global_std <= GROUP_EPS:
        global_std = 1.0
    step_sigma = {}
    for k, vals in step_utils.items():
        sd = float(np.std(vals)) if len(vals) >= 2 else global_std
        step_sigma[k] = sd if (math.isfinite(sd) and sd > GROUP_EPS) else global_std

    z_abs_all = []
    i_abs_all = []
    signed_i_all = []
    i_abs_by_k = defaultdict(list)
    active_groups = 0
    active_pos_uid_k = set()
    active_neg_uid_k = set()
    for (uid, k, grp_sign), items in grouped.items():
        if len(items) < 2:
            continue
        active_groups += 1
        if grp_sign > 0:
            active_pos_uid_k.add((uid, k))
        elif grp_sign < 0:
            active_neg_uid_k.add((uid, k))
        vals = np.array([u for _, u, _ in items], dtype=np.float64)
        denom = global_std if scale_scope == "global" else step_sigma[k]
        z = np.clip((vals - vals.mean()) / (denom + GROUP_EPS), -float(clip_post), float(clip_post))
        mods = float(beta_post) * z
        for (pair, _, osign), zv, iv in zip(items, z, mods, strict=True):
            z_abs_all.append(abs(float(zv)))
            i_abs_all.append(abs(float(iv)))
            if osign != 0:
                signed_i_all.append(float(osign * iv))
            i_abs_by_k[k].append(abs(float(iv)))
            for row in pair.search_rows:
                log_odds[row, pair.search_columns] = float(iv)

    def mean(xs):
        return float(np.mean(xs)) if len(xs) else 0.0

    all_attempts = [c for xs in source_attempts.values() for c in xs]
    stats = {
        "valid_turn_ratio": len(raw_all_utils) / max(attempted_turns, 1),
        "valid_turns": float(len(raw_all_utils)),
        "attempted_turns": float(attempted_turns),
        "avg_turns": mean(all_attempts),
        "search_token_len_mean": mean(lengths),
        "cf_u_mean": mean(all_utils),
        "cf_u_std": float(np.std(all_utils)) if all_utils else 0.0,
        "cf_u_k1_mean": mean(step_utils.get(1, [])),
        "cf_u_k2_mean": mean(step_utils.get(2, [])),
        "cf_u_k3_mean": mean(step_utils.get(3, [])),
        "cf_sigma_k1": float(step_sigma.get(1, 0.0)),
        "cf_sigma_k2": float(step_sigma.get(2, 0.0)),
        "cf_global_sigma": float(global_std) if all_utils else 0.0,
        "cf_z_abs_mean": mean(z_abs_all),
        "cf_i_post_abs_mean": mean(i_abs_all),
        "cf_signed_i_post_mean": mean(signed_i_all),
        "cf_i_post_k1_abs_mean": mean(i_abs_by_k.get(1, [])),
        "cf_i_post_k2_abs_mean": mean(i_abs_by_k.get(2, [])),
        "cf_i_post_k3_abs_mean": mean(i_abs_by_k.get(3, [])),
        "cf_active_group_ratio": active_groups / max(len(grouped), 1),
        "cf_pos_subgroup_ratio": len(active_pos_uid_k) / max(len(seen_uid_k), 1),
        "cf_neg_subgroup_ratio": len(active_neg_uid_k) / max(len(seen_uid_k), 1),
        "cf_dedup_same_doc_group_ratio": same_doc_groups / max(multi_item_groups, 1),
        "cf_dedup_contrast_group_ratio": contrast_groups / max(multi_item_groups, 1),
        "cf_direct_action_len_mean": mean(direct_act_lens),
        "cf_beta_post": float(beta_post),
    }
    stats.update({f"avg_turns/{source}": mean(vals) for source, vals in source_attempts.items()})
    return log_odds, {f"post_readiness/{k}": v for k, v in stats.items()}


def compute_cf_attr_traj_log_odds(
    batch,
    pairs: list[CounterfactualPair],
    cf_log_probs: torch.Tensor | None,
    attempted_turns: int,
    source_attempts: dict[str, list[int]],
    beta_post: float,
    clip_post: float = 3.0,
):
    """Compute within-trajectory relative ex-post counterfactual attribution log-odds:
        U_{i,k} = mean_{t in y_{k+1}} (log pi(y_{k+1,t} | h_{k+1}) - log pi(y_{k+1,t} | h_{k+1}^{without o_k}))
        For multi-search trajectories (K_i >= 2):
            U_tilde_{i,k} = U_{i,k} - mean_{j=1..K_i}(U_{i,j})
            I_post[i,k] = beta_post * clip(U_tilde_{i,k} / (sigma_within + eps), -clip_post, clip_post)
        Single-search trajectories (K_i == 1) strictly receive 0.0 (zero cross-trajectory / turn-count bias).
    """
    shape = batch.batch["response_mask"].shape
    log_odds = torch.zeros(shape, dtype=torch.float32)

    if pairs and (cf_log_probs is None or len(cf_log_probs) != len(pairs)):
        raise ValueError("Counterfactual log-prob count differs from prepared counterfactual pair count")

    old_lp = batch.batch["old_log_probs"].detach().cpu().float()
    resp_mask = batch.batch["response_mask"].detach().cpu().bool()
    cf_lp = cf_log_probs.detach().cpu().float() if cf_log_probs is not None else None

    step_utils = defaultdict(list)
    all_utils = []
    by_traj = defaultdict(list)
    lengths = []

    for idx, pair in enumerate(pairs):
        m = resp_mask[pair.next_row]
        if not m.any():
            continue
        diff = old_lp[pair.next_row][m] - cf_lp[idx][m]
        if not torch.isfinite(diff).all():
            continue
        u = float(diff.mean().item())
        step_utils[pair.search_k].append(u)
        all_utils.append(u)
        lengths.append(len(pair.search_columns))
        by_traj[pair.traj_uid].append((pair, u))

    centered_trajs = []
    all_tildes = []
    single_turn_trajs = 0
    for items in by_traj.values():
        if len(items) < 2:
            single_turn_trajs += 1
            continue
        vals = np.array([u for _, u in items], dtype=np.float64)
        tildes = vals - vals.mean()
        centered_trajs.append((items, tildes))
        all_tildes.extend(tildes.tolist())

    sigma_within = float(np.std(all_tildes)) if len(all_tildes) >= 2 else 1.0
    if not math.isfinite(sigma_within) or sigma_within <= GROUP_EPS:
        sigma_within = 1.0

    z_abs_all = []
    i_abs_all = []
    i_abs_by_k = defaultdict(list)
    for items, tildes in centered_trajs:
        z = np.clip(tildes / (sigma_within + GROUP_EPS), -float(clip_post), float(clip_post))
        mods = float(beta_post) * z
        for (pair, _), zv, iv in zip(items, z, mods, strict=True):
            z_abs_all.append(abs(float(zv)))
            i_abs_all.append(abs(float(iv)))
            i_abs_by_k[pair.search_k].append(abs(float(iv)))
            for row in pair.search_rows:
                log_odds[row, pair.search_columns] = float(iv)

    def mean(xs):
        return float(np.mean(xs)) if len(xs) else 0.0

    all_attempts = [c for xs in source_attempts.values() for c in xs]
    total_trajs = max(len(by_traj), 1)
    stats = {
        "valid_turn_ratio": len(all_utils) / max(attempted_turns, 1),
        "valid_turns": float(len(all_utils)),
        "attempted_turns": float(attempted_turns),
        "avg_turns": mean(all_attempts),
        "search_token_len_mean": mean(lengths),
        "cf_u_mean": mean(all_utils),
        "cf_u_std": float(np.std(all_utils)) if all_utils else 0.0,
        "cf_u_k1_mean": mean(step_utils.get(1, [])),
        "cf_u_k2_mean": mean(step_utils.get(2, [])),
        "cf_sigma_within": float(sigma_within),
        "cf_z_abs_mean": mean(z_abs_all),
        "cf_i_post_abs_mean": mean(i_abs_all),
        "cf_i_post_k1_abs_mean": mean(i_abs_by_k.get(1, [])),
        "cf_i_post_k2_abs_mean": mean(i_abs_by_k.get(2, [])),
        "cf_active_traj_ratio": len(centered_trajs) / total_trajs,
        "cf_single_turn_traj_ratio": single_turn_trajs / total_trajs,
        "cf_beta_post": float(beta_post),
    }
    stats.update({f"avg_turns/{source}": mean(vals) for source, vals in source_attempts.items()})
    return log_odds, {f"post_readiness/{k}": v for k, v in stats.items()}
