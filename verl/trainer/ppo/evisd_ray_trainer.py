"""EviSD training with action-aligned, outcome-anchored credit modulation."""

from pprint import pprint

import json
import os

import numpy as np
import ray
import torch
from tqdm import tqdm

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.ray_trainer import (
    RayPPOTrainer,
    _timer,
    apply_invalid_action_penalty,
    apply_kl_penalty,
    compute_advantage,
    compute_response_mask,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.trainer.ppo.evisd_teacher import (
    build_evisd_action_mask,
    build_evisd_teacher_batch,
    load_e5_evidence_map,
)
from verl.trainer.ppo.df_fkl_utils import DF_FKL_PRE_MODE, build_df_fkl_mask
from verl.trainer.ppo.hindsight_ns import (
    HINDSIGHT_NS_MODE,
    apply_hindsight_ns_advantages,
    build_hindsight_ns_batch,
    compute_hindsight_ns_modulation,
    prepare_hindsight_ns_trajectories,
)
from verl.trainer.ppo.evisd_utils import (
    CENTERED_PRE_MODE,
    HCR_PRE_MODE,
    TR_IS_PRE_MODE,
    apply_centered_pre_modulation,
    apply_evisd_advantage_modulation,
    apply_hcr_pre_modulation,
    apply_tr_is_advantage_modulation,
    validate_pre_config,
)
from verl.trainer.ppo.teacher_privilege import (
    enabled as dynamic_privilege_enabled,
    modulation_and_metrics,
    validate_config as validate_dynamic_privilege,
)
from verl.trainer.ppo.post_readiness import (
    ADDITIVE_MODE,
    ADDITIVE_MODES,
    CF_ATTR_POE_MODE,
    CF_ATTR_POE_MODES,
    CF_ATTR_TRAJ_POE_MODE,
    HCR_POST_MODE,
    POE_MODE,
    REGIME_MODE,
    action_boundary,
    apply_additive_bonus,
    apply_hcr_post_reweight,
    apply_post_readiness,
    build_counterfactual_batch,
    build_ref_batch,
    compute_additive_bonus,
    compute_cf_attr_log_odds,
    compute_cf_attr_traj_log_odds,
    compute_hcr_turn_weights,
    compute_modulation,
    compute_poe_log_odds,
    compute_regime_bonus,
    post_enabled,
    pre_weight,
    prepare_counterfactual_pairs,
    prepare_traces,
    readiness_mode,
    regime_group_gate_and_metrics,
    teacher_enabled,
    validate_post_config,
    zero_adv_group_ratio,
    zero_outcome_group_ratio,
)
from verl.utils.metric import reduce_metrics
from verl.utils.torch_functional import masked_mean
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_group_reward_separability_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    compute_traj_credit_metrics,
)

from agent_system.multi_turn_rollout import adjust_batch


class EviSDRayTrainer(RayPPOTrainer):
    """GRPO trainer that replaces broadcast credit with EviSD-modulated credit."""

    def _compute_hindsight_ns(self, batch, base_advantages):
        post = self.config.post_readiness
        nec_mode = str(post.get("hindsight_nec_mode", "dual_max"))
        enable_k1 = bool(post.get("hindsight_enable_k1", True))
        enable_nec = bool(post.get("hindsight_enable_necessity", True))
        enable_suf = bool(post.get("hindsight_enable_sufficiency", False))
        od_free = bool(post.get("hindsight_od_free", False))
        use_gold = bool(post.get("hindsight_use_gold_answer", False))
        include_losing = bool(post.get("hindsight_include_losing", False))
        include_k1_trajs = bool(post.get("hindsight_include_k1_trajs", False))
        all_wrong_rescue = bool(post.get("hindsight_all_wrong_rescue", False))
        trajs, source_attempts, win_multi_attempted = prepare_hindsight_ns_trajectories(
            batch,
            self.tokenizer,
            base_advantages,
            nec_mode=nec_mode,
            enable_k1=enable_k1,
            enable_necessity=enable_nec,
            enable_sufficiency=enable_suf,
            od_free=od_free,
            use_gold_answer=use_gold,
            include_losing=include_losing,
            include_k1_trajs=include_k1_trajs,
            all_wrong_rescue=all_wrong_rescue,
        )
        hs_batch, row_map = build_hindsight_ns_batch(batch, trajs, self.tokenizer)
        lp_tensor = None
        if hs_batch is not None:
            padded, pad_size = pad_dataproto_to_divisor(hs_batch, self.actor_rollout_wg.world_size)
            out = unpad_dataproto(self.actor_rollout_wg.compute_log_prob(padded), pad_size)
            lp_tensor = out.batch["old_log_probs"]
        return compute_hindsight_ns_modulation(
            batch,
            trajs,
            row_map,
            lp_tensor,
            source_attempts,
            win_multi_attempted,
            lambda_post=float(post.get("lambda_post", 0.2)),
            beta_post=float(post.get("beta_post", 0.45)),
            clip_post=float(post.get("clip_post", 3.0)),
            enable_k1=enable_k1,
            enable_necessity=enable_nec,
            enable_sufficiency=enable_suf,
            suf_thresh=float(post.get("hindsight_suf_thresh", 0.15)),
            od_free=od_free,
            dedup_doc_u=bool(post.get("dedup_doc_u", True)),
            scale_scope=str(post.get("cf_scale_scope", "global")),
            all_wrong_rescue=all_wrong_rescue,
            aw_lambda=float(post.get("hindsight_aw_lambda", 0.15)),
            aw_min_u=float(post.get("hindsight_aw_min_u", 0.50)),
            return_aw_adv=True,
        )

    def _compute_post_readiness(self, batch, privilege_stats=None):
        post = self.config.post_readiness
        mode = readiness_mode(post)
        if mode in CF_ATTR_POE_MODES:
            enable_k1 = True if mode == CF_ATTR_TRAJ_POE_MODE else bool(post.get("enable_k1", True))
            dedup_doc_u = bool(post.get("dedup_doc_u", False))
            direct_action = False if mode == CF_ATTR_TRAJ_POE_MODE else bool(post.get("cf_direct_action", False))
            unannotated_only = False if mode == CF_ATTR_TRAJ_POE_MODE else bool(post.get("cf_unannotated_only", False))
            scale_scope = str(post.get("cf_scale_scope", "per_step"))
            pairs, attempted_turns, source_attempts = prepare_counterfactual_pairs(
                batch, self.tokenizer, enable_k1=enable_k1, direct_action=direct_action,
                unannotated_only=unannotated_only, privilege_stats=privilege_stats,
            )
            cf_batch = build_counterfactual_batch(batch, pairs, self.tokenizer, direct_action=direct_action)
            cf_lp = None
            if cf_batch is not None:
                padded, pad_size = pad_dataproto_to_divisor(cf_batch, self.actor_rollout_wg.world_size)
                cf_out = unpad_dataproto(self.actor_rollout_wg.compute_log_prob(padded), pad_size)
                cf_lp = cf_out.batch["old_log_probs"]
            if mode == CF_ATTR_TRAJ_POE_MODE:
                return compute_cf_attr_traj_log_odds(
                    batch,
                    pairs,
                    cf_lp,
                    attempted_turns,
                    source_attempts,
                    float(post.get("beta_post", 0.45)),
                    float(post.get("clip_post", 3.0)),
                )
            center_scope = str(post.get("cf_center_scope", "uid_k"))
            if center_scope != "uid_k":
                # Outcome-conditioned subgroup centering requires GRPO advantages computed later in the step.
                return (pairs, cf_lp, attempted_turns, source_attempts), {}
            return compute_cf_attr_log_odds(
                batch,
                pairs,
                cf_lp,
                attempted_turns,
                source_attempts,
                float(post.get("beta_post", 0.45)),
                float(post.get("clip_post", 3.0)),
                enable_k1=enable_k1,
                dedup_doc_u=dedup_doc_u,
                direct_action=direct_action,
                center_scope=center_scope,
                scale_scope=scale_scope,
            )
        max_context = self.config.data.max_prompt_length + self.config.data.max_response_length
        traces, pair = prepare_traces(
            batch, self.tokenizer, post.empty_think_shell, max_context,
            token_scope=post.token_scope if mode in ADDITIVE_MODES else None,
        )
        worker = self.ref_policy_wg
        ref_batch = build_ref_batch(traces, self.tokenizer, pair, post.micro_batch_size_per_gpu)
        scores = None
        if ref_batch is not None:
            padded, pad_size = pad_dataproto_to_divisor(ref_batch, worker.world_size)
            scores = unpad_dataproto(worker.compute_post_readiness(padded), pad_size).batch
        shape = batch.batch["response_mask"].shape
        if mode == POE_MODE:
            return compute_poe_log_odds(traces, scores, shape, post.beta_post)
        if mode == HCR_POST_MODE:
            return (traces, scores), {}
        if mode == REGIME_MODE:
            return compute_regime_bonus(traces, scores, shape, post)
        if mode == ADDITIVE_MODE:
            return compute_additive_bonus(traces, scores, shape, post)
        return compute_modulation(traces, scores, shape, post.lambda_post, post.beta_post)

    def _score_teacher_for_step(self, batch, timing_raw, teacher_info_out, privilege_stats_out):
        if teacher_enabled(self.config):
            evisd_cfg = self.config.algorithm.get("evisd", {})
            df_fkl_pre = evisd_cfg.get("pre_injection_mode") == DF_FKL_PRE_MODE
            df_fkl_mode = str(self.config.actor_rollout_ref.actor.get("df_fkl_mode", "fkl"))
            need_topk = df_fkl_pre and df_fkl_mode == "fkl"
            with _timer("teacher_forward", timing_raw):
                teacher_out = self._compute_teacher_log_probs(
                    batch,
                    teacher_info_out=teacher_info_out,
                    privilege_stats_out=privilege_stats_out,
                    return_topk=int(evisd_cfg.get("df_fkl_topk", 32)) if need_topk else 0,
                    empty_gap_answer_cue=bool(evisd_cfg.get("df_fkl_empty_gap_cue", True)) if df_fkl_pre else False,
                )
                if isinstance(teacher_out, dict):
                    batch.batch["teacher_log_probs"] = teacher_out["old_log_probs"]
                    batch.batch["teacher_topk_ids"] = teacher_out["teacher_topk_ids"]
                    batch.batch["teacher_topk_probs"] = teacher_out["teacher_topk_probs"]
                else:
                    batch.batch["teacher_log_probs"] = teacher_out

    def _compute_teacher_log_probs(
        self,
        batch: DataProto,
        teacher_info_out: list | None = None,
        privilege_stats_out: list | None = None,
        return_topk: int = 0,
        empty_gap_answer_cue: bool = False,
    ):
        """Re-score the sampled response under its action-aligned privileged context."""
        evisd_cfg = self.config.algorithm.get("evisd", {})
        teacher_context = evisd_cfg.get("teacher_context", "evisd")

        if not hasattr(self, "_model_vocab_size"):
            from transformers import AutoConfig

            hf_config = AutoConfig.from_pretrained(
                self.config.actor_rollout_ref.model.path,
                trust_remote_code=self.config.actor_rollout_ref.model.get(
                    "trust_remote_code",
                    False,
                ),
            )
            self._model_vocab_size = int(hf_config.vocab_size)

        e5_evidence_map = None
        if teacher_context == "evisd_noisy_e5":
            if not hasattr(self, "_e5_evidence_map_loaded"):
                self._e5_evidence_map = load_e5_evidence_map(
                    evisd_cfg.get("e5_evidence_path"),
                )
                self._e5_evidence_map_loaded = True
            e5_evidence_map = self._e5_evidence_map

        teacher_batch = build_evisd_teacher_batch(
            batch=batch,
            tokenizer=self.tokenizer,
            max_prompt_length=self.config.data.max_prompt_length,
            truncation=self.config.data.get("truncation", "left"),
            teacher_context=teacher_context,
            model_vocab_size=self._model_vocab_size,
            teacher_info_out=teacher_info_out,
            e5_evidence_map=e5_evidence_map,
            privilege_config=self.config.get("teacher_privilege"),
            privilege_stats_out=privilege_stats_out,
            empty_gap_answer_cue=empty_gap_answer_cue,
        )
        if return_topk > 0:
            teacher_batch.meta_info["return_topk"] = int(return_topk)
        teacher_output = self.actor_rollout_wg.compute_log_prob(teacher_batch)
        if return_topk > 0:
            return {
                "old_log_probs": teacher_output.batch["old_log_probs"],
                "teacher_topk_ids": teacher_output.batch["teacher_topk_ids"],
                "teacher_topk_probs": teacher_output.batch["teacher_topk_probs"],
            }
        return teacher_output.batch["old_log_probs"]

    def fit(self):
        """
        Train with the original GRPO advantages modulated by EviSD.
        """
        from omegaconf import OmegaConf
        from verl.utils.tracking import Tracking

        validate_pre_config(self.config)
        validate_post_config(self.config)
        validate_dynamic_privilege(self.config)
        use_post = post_enabled(self.config)
        use_teacher = teacher_enabled(self.config)
        use_dynamic_privilege = use_teacher and dynamic_privilege_enabled(self.config.get("teacher_privilege"))
        post_mode = readiness_mode(self.config.get("post_readiness", {}))
        if use_post:
            post = self.config.post_readiness
            if post_mode in CF_ATTR_POE_MODES:
                evisd_c = self.config.algorithm.get("evisd", {})
                print(f"[post_readiness] mode={post_mode} lambda={pre_weight(self.config) if use_teacher else post.lambda_post} "
                      f"beta_pre={evisd_c.get('beta', 5.0)} beta_post={post.beta_post} "
                      f"clip_post={post.get('clip_post', 3.0)} enable_k1={post.get('enable_k1', True)} "
                      f"dedup_doc_u={post.get('dedup_doc_u', False)} "
                      f"cf_direct_action={post.get('cf_direct_action', False)} "
                      f"cf_sign_by_adv={post.get('cf_sign_by_adv', False)} "
                      f"cf_center_scope={post.get('cf_center_scope', 'uid_k')} "
                      f"cf_scale_scope={post.get('cf_scale_scope', 'per_step')} "
                      f"cf_unannotated_only={post.get('cf_unannotated_only', False)} "
                      f"teacher={use_teacher} (actor self-interventional)")
            else:
                _, search_id, answer_id = action_boundary(self.tokenizer, post.empty_think_shell)
                if post_mode == POE_MODE:
                    evisd_c = self.config.algorithm.get("evisd", {})
                    print(f"[post_readiness] mode={post_mode} lambda={pre_weight(self.config) if use_teacher else post.lambda_post} "
                          f"beta_pre={evisd_c.get('beta', 5.0)} beta_post={post.beta_post} "
                          f"teacher={use_teacher} search_id={search_id} answer_id={answer_id}")
                elif post_mode == HCR_POST_MODE:
                    evisd_c = self.config.algorithm.get("evisd", {})
                    print(f"[post_readiness] mode={post_mode} eta_post={post.get('eta_post', 0.5)} "
                          f"clip_post={post.get('clip_post', 3.0)} pre_mode={evisd_c.get('pre_injection_mode')} "
                          f"eta_pre={evisd_c.get('hcr_eta_pre', 0.25)} clip_pre={evisd_c.get('hcr_clip_pre', 2.0)} "
                          f"teacher={use_teacher} search_id={search_id} answer_id={answer_id}")
                elif post_mode == REGIME_MODE:
                    print(f"[post_readiness] mode={post_mode} alpha={post.alpha} tau_turn1={post.tau_turn1} "
                          f"tau_turn2plus={post.tau_turn2plus} enable_k1={post.get('enable_k1', True)} "
                          f"k2p_neg_deadzone={post.get('k2p_neg_deadzone', 0.0)} "
                          f"group_gate_mode={post.get('group_gate_mode', 'all')} "
                          f"scope={post.token_scope} teacher={use_teacher} "
                          f"search_id={search_id} answer_id={answer_id}")
                elif post_mode == ADDITIVE_MODE:
                    print(f"[readiness] alpha={post.alpha} tau={post.tau} scope={post.token_scope} "
                          f"norm={post.norm_mode} zero_group={post.zero_group_mode} teacher={use_teacher} "
                          f"search_id={search_id} answer_id={answer_id}")
                else:
                    print(f"[post_readiness] lambda_pre={pre_weight(self.config)} lambda_post={post.lambda_post} "
                          f"beta_post={post.beta_post} search_id={search_id} answer_id={answer_id}")

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0
        self._load_checkpoint()

        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="EviSD Training")
        self.global_steps += 1
        last_val_metrics = None

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}
                batch: DataProto = DataProto.from_single_dict(batch_dict)

                batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                non_tensor_batch_keys_to_pop = ["raw_prompt_ids", "data_source"]
                if "multi_modal_data" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("multi_modal_data")
                if "raw_prompt" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("raw_prompt")
                for key in ("reward_model", "metadata", "extra_info"):
                    if key in batch.non_tensor_batch:
                        non_tensor_batch_keys_to_pop.append(key)
                if "tools_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("tools_kwargs")
                if "env_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("env_kwargs")
                gen_batch = batch.pop(
                    batch_keys=batch_keys_to_pop,
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )

                is_last_step = self.global_steps >= self.total_training_steps

                with _timer("step", timing_raw):
                    with _timer("gen", timing_raw):
                        gen_batch_output = self.traj_collector.multi_turn_loop(
                            gen_batch=gen_batch,
                            actor_rollout_wg=self.actor_rollout_wg,
                            envs=self.envs,
                            is_train=True,
                        )

                    del batch
                    batch = gen_batch_output

                    batch = adjust_batch(self.config, batch)
                    batch.batch["response_mask"] = compute_response_mask(batch)

                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    with _timer("reward", timing_raw):
                        if self.use_rm:
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        if self.config.reward_model.launch_reward_fn_async:
                            future_reward = compute_reward_async.remote(batch, self.config, self.tokenizer)
                        else:
                            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                    with _timer("old_log_prob", timing_raw):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_loss = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy_loss": entropy_loss.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                    # Re-score each sampled action with its privileged teacher view.
                    evisd_cfg = self.config.algorithm.get("evisd", {})
                    _save_case_study = False
                    _teacher_info = None
                    privilege_stats = [] if use_dynamic_privilege else None
                    if use_teacher:
                        _save_case_study = (
                            evisd_cfg.get("save_case_study", False)
                            and evisd_cfg.get("enable", False)
                            and self.config.trainer.test_freq > 0
                            and self.global_steps % self.config.trainer.test_freq == 0
                        )
                        _teacher_info = [] if _save_case_study else None
                    self._score_teacher_for_step(batch, timing_raw, _teacher_info, privilege_stats)

                    if self.use_reference_policy:
                        with _timer("ref", timing_raw):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    post_modulation = None
                    if use_post and post_mode != HINDSIGHT_NS_MODE:
                        with _timer("post_readiness", timing_raw):
                            post_modulation, post_metrics = self._compute_post_readiness(
                                batch, privilege_stats=privilege_stats,
                            )
                            metrics.update(post_metrics)

                    if self.use_critic:
                        with _timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with _timer("adv", timing_raw):
                        reward_extra_infos_dict: dict[str, list]
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                        batch.batch["token_level_scores"] = reward_tensor

                        print(f"{list(reward_extra_infos_dict.keys())=}")
                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        if self.config.actor_rollout_ref.actor.get('use_invalid_action_penalty', True):
                            batch, invalid_metrics = apply_invalid_action_penalty(
                                batch,
                                invalid_action_penalty_coef=self.config.actor_rollout_ref.actor.invalid_action_penalty_coef,
                            )
                            metrics.update(invalid_metrics)

                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty)
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
                            use_pf_ppo=self.config.algorithm.use_pf_ppo,
                            pf_ppo_reweight_method=self.config.algorithm.pf_ppo.reweight_method,
                            pf_ppo_weight_pow=self.config.algorithm.pf_ppo.weight_pow,
                            step_advantage_w=self.config.algorithm.gigpo.step_advantage_w,
                            gigpo_mode=self.config.algorithm.gigpo.mode,
                            gigpo_enable_similarity=self.config.algorithm.gigpo.enable_similarity,
                            gigpo_similarity_thresh=self.config.algorithm.gigpo.similarity_thresh,
                        )

                        # Keep outcome-derived GRPO credit as the modulation anchor.
                        response_mask = batch.batch["response_mask"]
                        student_log_probs = batch.batch["old_log_probs"]
                        teacher_lp = batch.batch.get("teacher_log_probs")
                        base_advantages = batch.batch["advantages"]

                        if use_post and post_mode == CF_ATTR_POE_MODE and isinstance(post_modulation, tuple):
                            cf_pairs, cf_lp, cf_attempted, cf_sources = post_modulation
                            post_cfg = self.config.post_readiness
                            post_modulation, post_metrics = compute_cf_attr_log_odds(
                                batch,
                                cf_pairs,
                                cf_lp,
                                cf_attempted,
                                cf_sources,
                                float(post_cfg.get("beta_post", 0.45)),
                                float(post_cfg.get("clip_post", 3.0)),
                                enable_k1=bool(post_cfg.get("enable_k1", True)),
                                dedup_doc_u=bool(post_cfg.get("dedup_doc_u", False)),
                                direct_action=bool(post_cfg.get("cf_direct_action", False)),
                                center_scope=str(post_cfg.get("cf_center_scope", "uid_k")),
                                advantages=base_advantages,
                                scale_scope=str(post_cfg.get("cf_scale_scope", "per_step")),
                            )
                            metrics.update(post_metrics)

                        evisd_cfg = self.config.algorithm.get("evisd", {})
                        _evisd_intermediates = None
                        modulation_mask = None
                        search_score_policy = None
                        centered_pre = evisd_cfg.get("pre_injection_mode") == CENTERED_PRE_MODE
                        hcr_pre = evisd_cfg.get("pre_injection_mode") == HCR_PRE_MODE
                        df_fkl_pre = evisd_cfg.get("pre_injection_mode") == DF_FKL_PRE_MODE
                        tr_is_pre = evisd_cfg.get("pre_injection_mode") == TR_IS_PRE_MODE
                        if use_teacher and evisd_cfg.get("enable", False):
                            if df_fkl_pre:
                                fkl_mask, fkl_mask_metrics = build_df_fkl_mask(
                                    batch=batch,
                                    tokenizer=self.tokenizer,
                                    response_mask=response_mask,
                                    privilege_stats=privilege_stats,
                                    include_search=evisd_cfg.get("include_search", True),
                                    include_answer=evisd_cfg.get("include_answer", True),
                                    empty_gap_decision_only=bool(
                                        evisd_cfg.get("df_fkl_empty_gap_decision_only", True)
                                    ),
                                    positive_only=bool(evisd_cfg.get("df_fkl_positive_only", False)),
                                )
                                batch.batch["fkl_mask"] = fkl_mask
                                modulation_mask = fkl_mask
                                metrics.update(fkl_mask_metrics)
                                if use_dynamic_privilege:
                                    _, privilege_metrics, _ = modulation_and_metrics(
                                        privilege_stats, fkl_mask, teacher_lp, student_log_probs,
                                        self.config.teacher_privilege.empty_gap_mode,
                                    )
                                    metrics.update(privilege_metrics)
                            elif centered_pre:
                                search_mask = build_evisd_action_mask(
                                    batch, self.tokenizer, response_mask,
                                    include_search=evisd_cfg.get("include_search", True), include_answer=False,
                                )
                                answer_mask = build_evisd_action_mask(
                                    batch, self.tokenizer, response_mask,
                                    include_search=False, include_answer=evisd_cfg.get("include_answer", True),
                                )
                                modulation_mask = search_mask.bool() | answer_mask.bool()
                            elif evisd_cfg.get("action_only", False):
                                # Localize privileged guidance to generated action spans.
                                modulation_mask = build_evisd_action_mask(
                                    batch=batch,
                                    tokenizer=self.tokenizer,
                                    response_mask=response_mask,
                                    include_search=evisd_cfg.get("include_search", True),
                                    include_answer=evisd_cfg.get("include_answer", True),
                                )
                            if use_dynamic_privilege:
                                modulation_mask, privilege_metrics, search_score_policy = modulation_and_metrics(
                                    privilege_stats, modulation_mask, teacher_lp, student_log_probs,
                                    self.config.teacher_privilege.empty_gap_mode,
                                )
                                metrics.update(privilege_metrics)

                            if df_fkl_pre:
                                # DF-FKL supervises action tokens via direct Top-K Forward KL inside update_policy
                                # (no scalar EviSD advantage modulation shell on pre-retrieval).
                                evisd_metrics = {}
                            elif centered_pre:
                                batch.batch["advantages"], evisd_metrics, case = apply_centered_pre_modulation(
                                    batch, student_log_probs, teacher_lp, search_mask, answer_mask,
                                    privilege_stats, evisd_cfg,
                                )
                                if _save_case_study:
                                    _evisd_intermediates = case
                                    modulation_mask = case["search_mask"] | case["redundant_mask"] | case["answer_mask"]
                            elif hcr_pre:
                                hcr_result = apply_hcr_pre_modulation(
                                    advantages=batch.batch["advantages"],
                                    student_log_probs=student_log_probs,
                                    teacher_log_probs=teacher_lp,
                                    response_mask=response_mask,
                                    modulation_mask=modulation_mask,
                                    eta_pre=float(evisd_cfg.get("hcr_eta_pre", 0.25)),
                                    clip_pre=float(evisd_cfg.get("hcr_clip_pre", 2.0)),
                                    return_intermediates=_save_case_study,
                                )
                                if _save_case_study:
                                    (
                                        batch.batch["advantages"],
                                        evisd_metrics,
                                        _evisd_intermediates,
                                    ) = hcr_result
                                else:
                                    batch.batch["advantages"], evisd_metrics = hcr_result
                            elif tr_is_pre:
                                poe_post_log_odds = post_modulation if (use_post and post_mode in {POE_MODE, *CF_ATTR_POE_MODES}) else None
                                sign_post_by_adv = bool(
                                    use_post
                                    and post_mode in CF_ATTR_POE_MODES
                                    and self.config.post_readiness.get("cf_sign_by_adv", False)
                                )
                                silence_gate_tau = (
                                    float(self.config.post_readiness.get("cf_silence_gate_tau", 0.0))
                                    if (use_post and post_mode in CF_ATTR_POE_MODES)
                                    else 0.0
                                )
                                modulation_result = apply_tr_is_advantage_modulation(
                                    advantages=batch.batch["advantages"],
                                    student_log_probs=student_log_probs,
                                    teacher_log_probs=teacher_lp,
                                    response_mask=response_mask,
                                    modulation_mask=modulation_mask,
                                    evisd_lambda=evisd_cfg.get("lambda", 0.2),
                                    return_intermediates=_save_case_study,
                                    search_score_policy=search_score_policy,
                                    post_log_odds=poe_post_log_odds,
                                    sign_post_by_adv=sign_post_by_adv,
                                    silence_gate_tau=silence_gate_tau,
                                )
                                if _save_case_study:
                                    (
                                        batch.batch["advantages"],
                                        evisd_metrics,
                                        _evisd_intermediates,
                                    ) = modulation_result
                                else:
                                    batch.batch["advantages"], evisd_metrics = modulation_result
                            else:
                                poe_post_log_odds = post_modulation if (use_post and post_mode in {POE_MODE, *CF_ATTR_POE_MODES}) else None
                                sign_post_by_adv = bool(
                                    use_post
                                    and post_mode in CF_ATTR_POE_MODES
                                    and self.config.post_readiness.get("cf_sign_by_adv", False)
                                )
                                silence_gate_tau = (
                                    float(self.config.post_readiness.get("cf_silence_gate_tau", 0.0))
                                    if (use_post and post_mode in CF_ATTR_POE_MODES)
                                    else 0.0
                                )
                                modulation_result = apply_evisd_advantage_modulation(
                                    advantages=batch.batch["advantages"],
                                    student_log_probs=student_log_probs,
                                    teacher_log_probs=teacher_lp,
                                    response_mask=response_mask,
                                    modulation_mask=modulation_mask,
                                    beta=evisd_cfg.get("beta", 1.5),
                                    evisd_lambda=evisd_cfg.get("lambda", 0.2),
                                    return_intermediates=_save_case_study,
                                    search_score_policy=search_score_policy,
                                    post_log_odds=poe_post_log_odds,
                                    sign_post_by_adv=sign_post_by_adv,
                                    silence_gate_tau=silence_gate_tau,
                                )
                                if _save_case_study:
                                    (
                                        batch.batch["advantages"],
                                        evisd_metrics,
                                        _evisd_intermediates,
                                    ) = modulation_result
                                else:
                                    batch.batch["advantages"], evisd_metrics = modulation_result
                            metrics.update(evisd_metrics)

                        if use_post:
                            if post_mode == HINDSIGHT_NS_MODE:
                                with _timer("post_readiness", timing_raw):
                                    hs_mod, hs_aw_adv, hs_metrics = self._compute_hindsight_ns(batch, base_advantages)
                                metrics.update(hs_metrics)
                                batch.batch["advantages"] = apply_hindsight_ns_advantages(
                                    base_advantages, batch.batch["advantages"], hs_mod, hs_aw_adv,
                                )
                            elif post_mode in {POE_MODE, *CF_ATTR_POE_MODES}:
                                if (not (use_teacher and evisd_cfg.get("enable", False))) or df_fkl_pre:
                                    eff_post = post_modulation.to(device=base_advantages.device, dtype=base_advantages.dtype)
                                    if post_mode in CF_ATTR_POE_MODES and self.config.post_readiness.get("cf_sign_by_adv", False):
                                        eff_post = torch.sign(base_advantages) * eff_post
                                    poe_mod = float(self.config.post_readiness.lambda_post) * torch.tanh(eff_post)
                                    batch.batch["advantages"] = apply_post_readiness(
                                        base_advantages, batch.batch["advantages"], poe_mod,
                                    )
                            elif post_mode == HCR_POST_MODE:
                                hcr_traces, hcr_scores = post_modulation
                                post_weights, hcr_post_metrics = compute_hcr_turn_weights(
                                    hcr_traces,
                                    hcr_scores,
                                    base_advantages,
                                    response_mask,
                                    self.config.post_readiness,
                                )
                                metrics.update(hcr_post_metrics)
                                metrics["post_readiness/zero_adv_group_ratio"] = zero_adv_group_ratio(
                                    batch, base_advantages,
                                )
                                batch.batch["advantages"] = apply_hcr_post_reweight(
                                    batch.batch["advantages"], post_weights,
                                )
                            elif post_modulation.shape != response_mask.shape:
                                raise ValueError("Post-readiness scores must align with the PPO response rows and tokens")
                            elif post_mode == REGIME_MODE:
                                metrics["post_readiness/zero_adv_group_ratio"] = zero_adv_group_ratio(
                                    batch, base_advantages,
                                )
                                gated_post, gate_metrics = regime_group_gate_and_metrics(
                                    batch, base_advantages, post_modulation,
                                    self.config.post_readiness.get("group_gate_mode", "all"),
                                )
                                metrics.update(gate_metrics)
                                batch.batch["advantages"] = apply_additive_bonus(
                                    batch.batch["advantages"], gated_post, "keep",
                                )
                            elif post_mode == ADDITIVE_MODE:
                                metrics["readiness/zero_outcome_group_ratio"] = zero_outcome_group_ratio(
                                    batch, base_advantages,
                                )
                                batch.batch["advantages"] = apply_additive_bonus(
                                    base_advantages, post_modulation, self.config.post_readiness.zero_group_mode,
                                )
                            else:
                                batch.batch["advantages"] = apply_post_readiness(
                                    base_advantages, batch.batch["advantages"], post_modulation,
                                )
                        if use_teacher:
                            delta_t = (teacher_lp - student_log_probs) * response_mask
                            metrics["evisd/teacher_student_gap_mean"] = masked_mean(delta_t, response_mask).item()
                            metrics["evisd/teacher_student_gap_std"] = masked_mean(
                                delta_t ** 2,
                                response_mask,
                            ).sqrt().item()
                        metrics.update(compute_group_reward_separability_metrics(batch=batch))
                        metrics.update(
                            compute_traj_credit_metrics(
                                batch=batch,
                                tokenizer=self.tokenizer,
                                credit=batch.batch["advantages"],
                                prefix="action_credit/effective_adv",
                            )
                        )

                        if _save_case_study and _evisd_intermediates is not None:
                            save_dir = evisd_cfg.get("case_study_dir", "case_study")
                            n_groups = evisd_cfg.get("case_study_n", 16)
                            os.makedirs(save_dir, exist_ok=True)
                            save_path = os.path.join(save_dir, f"step_{self.global_steps}.jsonl")

                            bs = response_mask.shape[0]
                            turn_steps = batch.non_tensor_batch.get("turn_step", np.zeros(bs, dtype=object))
                            traj_uids = batch.non_tensor_batch.get("traj_uid", np.array([""] * bs, dtype=object))
                            episode_rewards_arr = batch.non_tensor_batch.get("episode_rewards", np.zeros(bs, dtype=object))
                            episode_lengths_arr = batch.non_tensor_batch.get("episode_lengths", np.zeros(bs, dtype=object))
                            data_sources = batch.non_tensor_batch.get("data_source", np.array(["unknown"] * bs, dtype=object))
                            uids = batch.non_tensor_batch.get("uid", np.array([""] * bs, dtype=object))
                            response_ids = batch.batch["responses"]
                            prompt_ids = batch.batch["prompts"] if "prompts" in batch.batch else batch.batch["input_ids"]
                            advantages_after = batch.batch["advantages"]

                            act_mask = modulation_mask if modulation_mask is not None else torch.zeros_like(response_mask)

                            # Group samples by (uid, turn_step) so that the same question
                            # at the same step appears together.  Within each group we
                            # further split by episode_reward > 0 (correct) vs <= 0 (wrong)
                            # to enable paired comparison of optimal vs sub-optimal
                            # actions on the same privileged context.
                            import random as _rng
                            from collections import defaultdict

                            group_map = defaultdict(list)  # key=(uid, turn_step) -> [sample_idx]
                            for i in range(bs):
                                mask_i = response_mask[i].bool()
                                if mask_i.sum().item() == 0:
                                    continue
                                key = (str(uids[i]), int(turn_steps[i]))
                                group_map[key].append(i)

                            # Select groups that have both correct and wrong trajectories
                            # (most informative for visualising EviSD signal), then fill
                            # remaining slots with any groups.
                            paired_groups = []
                            unpaired_groups = []
                            for key, idxs in group_map.items():
                                n_correct = sum(1 for i in idxs if float(episode_rewards_arr[i]) > 0)
                                n_wrong = len(idxs) - n_correct
                                if n_correct > 0 and n_wrong > 0:
                                    paired_groups.append(key)
                                else:
                                    unpaired_groups.append(key)

                            _rng.seed(self.global_steps)
                            _rng.shuffle(paired_groups)
                            _rng.shuffle(unpaired_groups)
                            selected_groups = (paired_groups + unpaired_groups)[:n_groups]

                            total_saved = 0
                            with open(save_path, "w") as f:
                                for group_key in selected_groups:
                                    idxs = group_map[group_key]
                                    # Sort: correct (reward > 0) first, then wrong
                                    idxs_sorted = sorted(idxs, key=lambda i: -float(episode_rewards_arr[i]))

                                    for i in idxs_sorted:
                                        mask_i = response_mask[i].bool()

                                        token_ids_i = response_ids[i][mask_i].cpu().tolist()
                                        tokens_i = [self.tokenizer.decode([tid]) for tid in token_ids_i]

                                        resp_text = self.tokenizer.decode(response_ids[i], skip_special_tokens=True)
                                        prompt_text = self.tokenizer.decode(prompt_ids[i], skip_special_tokens=True)

                                        ti = _teacher_info[i] if _teacher_info and i < len(_teacher_info) else {}

                                        is_correct = float(episode_rewards_arr[i]) > 0

                                        record = {
                                            "global_step": self.global_steps,
                                            "sample_idx": i,
                                            "data_source": str(data_sources[i]),
                                            "uid": str(uids[i]),
                                            "traj_uid": str(traj_uids[i]),
                                            "turn_step": int(turn_steps[i]),
                                            "episode_reward": float(episode_rewards_arr[i]),
                                            "episode_length": float(episode_lengths_arr[i]),
                                            "is_correct": is_correct,
                                            "action_type": ti.get("action_type", "unknown"),
                                            "privileged_prefix": ti.get("privileged_prefix", ""),
                                            "prompt_text": prompt_text[-800:],
                                            "response_text": resp_text,
                                            "per_token": {
                                                "tokens": tokens_i,
                                                "token_ids": token_ids_i,
                                                "student_log_prob": student_log_probs[i][mask_i].cpu().tolist(),
                                                "teacher_log_prob": teacher_lp[i][mask_i].cpu().tolist(),
                                                "delta": _evisd_intermediates["delta"][i][mask_i].cpu().tolist(),
                                                "evisd_score": _evisd_intermediates["evisd_score"][i][mask_i].cpu().tolist(),
                                                "evisd_bonus": _evisd_intermediates["evisd_bonus"][i][mask_i].cpu().tolist(),
                                                "advantage_before": _evisd_intermediates["advantages_before"][i][mask_i].cpu().tolist(),
                                                "advantage_after": advantages_after[i][mask_i].cpu().tolist(),
                                                "action_mask": act_mask[i][mask_i].cpu().tolist(),
                                            },
                                        }
                                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                                        total_saved += 1
                            print(f"[EviSD Case Study] Saved {total_saved} samples "
                                  f"({len(selected_groups)} groups, {len(paired_groups[:n_groups])} paired) to {save_path}")

                    if self.use_critic:
                        with _timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    if self.config.trainer.critic_warmup <= self.global_steps:
                        with _timer("update_actor", timing_raw):
                            # Standard GRPO update using the EviSD-modulated advantages.
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        with _timer("dump_rollout_generations", timing_raw):
                            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
                            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
                            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                            self._dump_generations(
                                inputs=inputs,
                                outputs=outputs,
                                scores=scores,
                                reward_extra_infos_dict=reward_extra_infos_dict,
                                dump_path=rollout_data_dir,
                            )

                    should_save = self.config.trainer.save_freq > 0 and (
                        is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                    )
                    save_first = self.config.trainer.get("save_before_validation", False)
                    if should_save and save_first:
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                    test_start_step = self.config.trainer.get("test_start_step", 0)
                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or (self.global_steps >= test_start_step and self.global_steps % self.config.trainer.test_freq == 0)):
                        with _timer("testing", timing_raw):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    if should_save and not save_first:
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                metrics.update({
                    "training/global_step": self.global_steps,
                    "training/epoch": epoch,
                })
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1
                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return
