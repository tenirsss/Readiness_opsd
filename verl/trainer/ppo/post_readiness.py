"""Bounded, post-retrieval credit for the original per-turn EviSD rollout layout."""

import math
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from os.path import commonprefix

import numpy as np
import torch
from verl.trainer.ppo.evisd_utils import CENTERED_PRE_MODE, HCR_PRE_MODE

DEFAULT_SHELL = "<think>\n\n</think>\n<"
SEARCH_MARKER = re.compile(r"</?search(?=[>\s]|$)", re.I)
SEARCH = re.compile(r"<search>(.*?)</search>", re.I | re.S)
STRUCTURE = re.compile(r"</?(?:think|search|answer|documents|information)>", re.I)
THINK = re.compile(r"<think>.*?</think>", re.I | re.S)
OBSERVATION = re.compile(r"<(documents|information)>(.*?)</\1>", re.I | re.S)
GROUP_EPS = 1e-6
ADDITIVE_MODE = "additive_pbrs"
REGIME_MODE = "regime_aware_additive"
LEGACY_MODE = "group_zscore_mult"
HCR_POST_MODE = "hcr_turn_reweight"
POE_MODE = "poe_log_ratio"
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
    elif mode == POE_MODE:
        weight = post.get("beta_post", 0.8)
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
    return pre_weight(config) != 0


def validate_post_config(config):
    post = config.get("post_readiness", {})
    mode = readiness_mode(post)
    if post.get("enable", False) and mode not in {LEGACY_MODE, HCR_POST_MODE, POE_MODE, *ADDITIVE_MODES}:
        raise ValueError(f"Unknown post_readiness mode: {mode}")
    if not post_enabled(config):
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
