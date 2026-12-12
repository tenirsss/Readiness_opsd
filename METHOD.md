# Method & Developer Architecture Guide (`Readiness_opsd`)

> **Companion to [REPRODUCE.md](REPRODUCE.md)**: `REPRODUCE.md` covers environment setup, Docker image (`browse:1.0`), datasets, training/evaluation launch commands, and pending TODOs. This document (`METHOD.md`) gives a fresh researcher or coding agent everything needed to **understand the current method, mathematical formulation, empirical lessons, and exact code entry points**—and start modifying/iterating immediately after `git clone`.

---

## 1. Problem & Design Philosophy

Multi-turn search-augmented RL agents (e.g., Search-R1 + GRPO) suffer from severe **turn-level credit assignment** ambiguity: a trajectory receives only a single terminal EM reward $R \in \{0, 1\}$, so helpful searches, redundant searches, and misleading ("poison") searches inside the same trajectory all inherit the same scalar advantage $A_i$.

Static **On-Policy Self-Distillation (EviSD / static OPSD)** injects all gold supporting evidence into a privileged teacher prompt at every turn, raising 7-domain macro EM from ~36.5% to **41.09%**, yet introduces two structural bottlenecks:
1. **Ex-Ante Perspective Lag**: Showing already-retrieved or future-hop evidence at Turn 1 encourages copying the raw multi-hop question verbatim (~100% 1st-turn copy rate) and fails to penalize redundant searches once all evidence is already covered.
2. **No Ex-Post Feedback on Retrieval Utility**: On unannotated single-hop/open-domain queries (NQ / TriviaQA / PopQA) or Turn $\ge 2$ searches where the model actually observes retrieved documents $o_k$, ex-ante teacher guidance cannot judge whether $o_k$ causally helped or misled the next step.

Our current framework (**Dual Self-Interventional EviSD**, latest zero-bias variants `frontier_cf_pos_act_k2p` / `frontier_cf_outcome_act_k2p`) addresses both orthogonally in a single bounded log-odds space:
- **Ex-Ante (Before Seeing $o_k$) — Dynamic Frontier OPSD**: Dynamically prunes already-covered evidence, gates remaining evidence by hop reachability, and hard-penalizes searching when the evidence gap is empty. Dominates Turn 1 ($k=1$) decomposition and early-stopping.
- **Ex-Post (After Seeing $o_k$, $k \ge 2$) — Outcome-Conditioned Direct-Action Counterfactual Attribution**: Uses the on-policy actor itself to ablate $o_k$ and measure its direct causal impact on the pure next-step action (`<search>` / `<answer>`), denoised by same-document pooling and **centered strictly within same-outcome subgroups** (`cf_center_scope=uid_k_pos_only` or `uid_k_outcome`) so that $\mathbb{E}[\operatorname{sign}(A_i)\cdot I^{\text{post}}_{i,k}\mid \text{uid}, k] \equiv 0$.

---

## 2. Mathematical Formulation

### 2.1 Ex-Ante: Dynamic Frontier OPSD (All Turns; Sole Signal at $k=1$)

The active policy $\pi_\theta$ serves as both student and privileged teacher. On generated action spans (`<search>` and `<answer>`), the token-level log-probability gap is:

$$\Delta^{\text{pre}}_{i,k,t} = \operatorname{stop\_grad}\!\Big(\log \pi_\theta(a_{k,t} \mid h_k, \mathcal{E}_{\text{frontier}}(h_k)) - \log \pi_\theta(a_{k,t} \mid h_k)\Big)$$

The dynamic privileged context $\mathcal{E}_{\text{frontier}}(h_k)$ is constructed on CPU per turn by `select_evidence` in `verl/trainer/ppo/teacher_privilege.py`:
1. **Remaining-Evidence Masking (`enable_remaining_mask=True`)**: For annotated trajectories, each gold evidence unit is marked covered if any retrieved `<documents>` block with a matching title covers all of its key sentences with stopword-filtered bag-of-words recall $\ge \tau_{\text{cov}} = 0.65$. Covered units are removed, leaving remaining gap $R_k$.
2. **Hop-Progressive Frontier Gating (`enable_hop_progressive=True`)**: From $R_k$, keep only units whose title (or fallback multi-word named entity) is anchored in the question or previously retrieved documents, forming the reachable frontier $F_k \subseteq R_k$ (if $F_k = \emptyset$ while $R_k \ne \emptyset$, fall back to $R_k$). This prevents spoiling later hops at Turn 1.
3. **Empty-Gap Early-Stop Penalty (`empty_gap_mode="penalize"`)**: If the question has gold evidence annotations and $R_k = \emptyset$ (all gold evidence is already in context), yet the agent still emits `<search>`, `modulation_and_metrics` sets `search_score_policy = -1`, forcing the final modulation score on that row to `-1.0`.

### 2.2 Ex-Post: Outcome-Signed Direct-Action Counterfactual Attribution ($k \ge 2$)

Requires **zero gold answers or supporting-fact labels** (fully orthogonal to privileged teacher supervision). For every valid search turn $k \ge 2$ (`enable_k1=False`) that is followed by a valid next turn $k+1$ (`prepare_counterfactual_pairs` in `verl/trainer/ppo/post_readiness.py`):

1. **Last-Observation Ablation (`_ablate_last_observation`)**: Replace the last `<documents>...</documents>` (or `<information>...</information>`) block in turn $k+1$'s prompt $h_{k+1}$ with empty tags `<documents></documents>`, producing counterfactual prompt $h_{k+1}^{\setminus o_k}$.
2. **Empty-Think-Shell Direct-Action Scoring (`cf_direct_action=True`)**: Extract the single pure action span $a_{k+1} \in \{\text{<search>...</search>},\, \text{<answer>...</answer>}\}$ from turn $k+1$, replace turn $k+1$'s `<think>...</think>` with the fixed shell `DIRECT_ACT_SHELL = "<think>\n\n</think>\n"`, and score both factual and counterfactual pairs with the on-policy actor:

$$U^{\text{direct}}_{i,k} = \frac{1}{|a_{k+1}|}\sum_{t \in a_{k+1}}\Big[\log \pi_\theta(a_{k+1,t} \mid h_{k+1}, \text{shell}) - \log \pi_\theta(a_{k+1,t} \mid h_{k+1}^{\setminus o_k}, \text{shell})\Big]$$

3. **Same-Document Pooling (`dedup_doc_u=True`)**: Within each centering group, trajectories that retrieved the exact same normalized document string (`obs_key`) have their raw $U_{i,k}$ averaged into $\hat{U}_{i,k}$. If all rollouts in a group retrieved the identical document, their centered attribution is strictly `0.0`, eliminating downstream sampling variance.
4. **Within-Outcome Subgroup Centering + Batch-Level Step Scaling (`compute_cf_attr_log_odds`, `cf_center_scope`)**:
   - **Critical Invariant**: When multiplying $I^{\text{post}}$ by $\operatorname{sign}(A_i)$, centering across a *mixed* `(uid, k)` group (legacy `cf_center_scope="uid_k"`) leaks a strictly positive covariance shift $\mathbb{E}[\operatorname{sign}(A_i)(\hat{U}_{i,k} - \bar{U}_{\text{uid},k})] = \operatorname{Cov}(\operatorname{sign}(A_i), \hat{U}_{i,k}) > 0$, incentivizing unnecessary $k=2$ searches on *both* correct and wrong trajectories (see Section 3, Lesson 7).
   - To enforce **zero net search-turn bias** ($\mathbb{E}[\operatorname{sign}(A_i)\cdot I^{\text{post}}_{i,k} \mid \text{uid}, k] \equiv 0$), we center strictly within same-outcome subgroups $G$ (computed immediately after GRPO `compute_advantage`):
     - `cf_center_scope="uid_k_outcome"`: partition each `(uid, k)` into `A_i > 0` and `A_i < 0` subgroups (`(uid, k, sign(A_i))`), centering winners only against winners and losers only against losers (skipping subgroups of size `< 2`).
     - `cf_center_scope="uid_k_pos_only"` *(recommended cleanest default)*: center only within the winning subgroup `(uid, k, A_i > 0)` and set `I_post = 0.0` for all `A_i <= 0` rollouts. This eliminates both the covariance bias and the false-penalty risk on failed trajectories where retrieval $o_k$ was actually helpful but final answer extraction failed.

$$I^{\text{post}}_{i,k} = \beta_{\text{post}} \cdot \operatorname{clip}\!\left(\frac{\hat{U}_{i,k} - \bar{U}_{G}}{\sigma_k + \epsilon},\; -c,\; c\right)$$

where $\bar{U}_{G}$ is the subgroup mean, $\sigma_k$ is the **batch-wide** standard deviation of $\hat{U}$ at search step $k$ (defaults: $\beta_{\text{post}}=0.45$, $c=3.0$, $\epsilon=10^{-6}$). $I^{\text{post}}_{i,k}$ is written **only** onto the interior query tokens of turn $k$'s `<search>...</search>` (`_query_span`).

### 2.3 Unified PoE Log-Odds Fusion & Four-Quadrant Causal Ordering

In `apply_evisd_advantage_modulation` (`verl/trainer/ppo/evisd_utils.py`), ex-ante and ex-post log-ratios are summed inside a single bounded $\tanh$:

$$\hat{A}_{i,k,t} = A_i + \lambda\,|A_i|\,\tanh\!\Big(\beta_{\text{pre}}\,\Delta^{\text{pre}}_{i,k,t} + \operatorname{sign}(A_i)\cdot I^{\text{post}}_{i,k,t}\Big)\cdot m_{i,k,t}$$

- **Why $|A_i|$ for $\Delta^{\text{pre}}$ vs. $\operatorname{sign}(A_i)$ for $I^{\text{post}}$?**
  - $\Delta^{\text{pre}}$ uses privileged gold evidence and already encodes **absolute action quality** (positive = good, negative = bad), so multiplying by $|A_i|$ always pulls good actions up and pushes bad actions down.
  - $I^{\text{post}}$ is an unsupervised **causal responsibility magnitude** (did $o_k$ drive the next action?) without a correctness label. Multiplying by $\operatorname{sign}(A_i)$ (`cf_sign_by_adv=True`) aligns causal responsibility with the trajectory outcome:

| Trajectory Outcome | Causal Role of Retrieved Doc $o_k$ | $I^{\text{post}}$ | $\operatorname{sign}(A_i)\cdot I^{\text{post}}$ | Advantage Effect vs. Baseline $A_i$ |
| --- | --- | :---: | :---: | --- |
| **Correct ($A > 0$)** | High-impact helpful search | $+$ | $+$ | **Strongest positive boost** ($> A_i$) |
| **Correct ($A > 0$)** | Duplicate / unused search | $-$ | $-$ | **Trimmed bonus** ($< A_i$) |
| **Wrong ($A < 0$)** | Unused / benign search (not root cause) | $-$ | $+$ | **Softened penalty** (less negative than $A_i$) |
| **Wrong ($A < 0$)** | High-impact poison / misleading search | $+$ | $-$ | **Strongest penalty** (more negative than $A_i$) |

*(Verified deterministically by `test_cf_attr_direct_action_and_outcome_signed` in `tests/test_cf_attr_poe.py`: `Correct+Helpful > +A > Correct+Dup >> Wrong+Low > -A > Wrong+Poison`.)*

---

## 3. Evolution & Do-Not-Repeat Failure Ledger

Read this before proposing new credit-assignment ideas—every dead end below was empirically isolated on the 51,713-question 7-domain benchmark or offline diagnostics:

1. **Static OPSD Perspective Lag (`orig300`: 41.09% → `frontier300`: 42.88%)**
   - *Symptom*: Feeding all gold evidence statically at every turn caused **99.7%–100%** 1st-turn verbatim question copying and **2.05** avg searches on single-hop NQ.
   - *Fix*: Dynamic Frontier OPSD (`enable_remaining_mask=True, enable_hop_progressive=True, empty_gap_mode=penalize`) raised 7-domain macro EM by **+1.79 pp** (`42.88%`), cut 1st-turn copy rate to **16.5%–34.4%**, and cut NQ searches to **1.53**.
2. **Legacy Stop-Odds $\Delta S_k$ Failure (`frontier_post` 41.88%, `v25` 40.63%, `hcr` 41.05%, `poe` 40.70%)**
   - *Root Cause*: Measuring frozen-ref logit shift toward `<answer>` vs. `<search>` has a **14× turn-depth bias** (`k=1` nearly always positive, `k>=2` negative) and almost zero within-group discrimination. Offline diagnostics (`scripts/diagnose_counterfactual_tool_attr_v2.py`, 236 trajectories / 513 turns) showed $\Delta S_k$ negatively correlates with multi-hop decomposition (AUC **0.400**) and achieves only **0.241** AUC on unannotated NQ (vs. **0.781** for counterfactual $U_k$; helpful-vs-duplicate AUC **0.865 vs. 0.583**; within-trajectory `EM=1` helpful > duplicate **93.0% vs. 18.6%**).
   - *Takeaway*: **Do not build further methods on Stop-Odds $\Delta S_k$**; legacy modes remain in `post_readiness.py` strictly for ablation reproducibility.
3. **$k=1$ "Zero-Document Cliff" & Why Within-Trajectory Centering Fails (`cf_poe300` v1: 41.32%)**
   - *Symptom*: Applying $U_k$ at all turns cut duplicate searches **2×–6×** and beat Frontier on NQ (`47.15%`), TriviaQA (`63.32%`), and HotpotQA (`42.47%`), but collapsed 1st-turn question copying back to **99.7%–100%** (2Wiki `-1.56 pp`, Bamboogle `-9.60 pp`).
   - *Root Cause*: At $k=1$, prior document count is 0, so ablating $o_1$ drops the model from "with document" to "closed-book". Copying the full question and answering in 1 turn naturally produces huge $U_1 \approx 0.75$ vs. $U_2 \approx 0.25$ (~3× depth gap), crushing multi-hop decomposition. The same 3× depth gap invalidates within-trajectory centering (`cf_attr_traj_poe`), which systematically splits every 2-search trajectory into `k=1` positive and `k=2` negative.
   - *Fix*: Stage decoupling via `enable_k1=False` (Frontier owns $k=1$ decomposition; CF owns $k \ge 2$ marginal utility; also saves ~60% CF compute).
4. **Same-Document Downstream Variance (`dedup_doc_u=True`)**
   - *Root Cause*: Multiple rollouts in the same `(uid, k)` group often retrieve the exact same document $o_k$, yet receive opposite centered scores solely from stochastic differences in sampled turn $k+1$ responses.
   - *Fix*: Pool $U_{i,k}$ by `obs_key` inside each `(uid, k)` group before centering.
5. **The `<think>` Double Trap: d-Separation + Think-Copy Novelty Hacking (`cf_k2p_poe300` v2: 41.33%)**
   - *Symptom*: Disabling $k=1$ restored Turn-1 decomposition and hit Frontier-family highs on HotpotQA (**42.70%**) and MuSiQue (**17.67%**), yet regressed on PopQA (`-3.19 pp`), 2Wiki (`-2.48 pp`), and NQ (`-1.16 pp`).
   - *Root Cause*: Scoring full response `<think>...</think><action>` suffers from (a) causal d-separation when `<think>` paraphrases $o_k$ before the action, and (b) **novelty hacking**, where the policy searches obscure/off-topic phrases at Turn 2 and copies them into `<think>`, causing a huge likelihood drop when $o_2$ is ablated.
   - *Fix*: `cf_direct_action=True` (empty `<think>` shell, scoring only `<search>` / `<answer>`).
6. **Unsigned `|A|` Sign Inversion on Wrong Trajectories ($A < 0$)**
   - *Symptom*: In both CF v1 and v2, ~**40%** of wrong trajectories ($A < 0$) received inverted credit (e.g., `adv = -0.80` receiving `I_post = +7.05`), rewarding misleading/poison documents and driving timeout hacking (`max_steps_no_answer` on MuSiQue jumped **11×**, from `0.5%` to `5.8%`).
   - *Fix*: `cf_sign_by_adv=True` (must be paired with Lesson 7 below!).
7. **Mixed-Group Covariance Positive Bias (`frontier_cf_signed_act_k2p` v3: 38.68% @100 → 36.13% @200 → 40.71% @300)**
   - *What v3 successfully fixed*: `cf_direct_action=True` eliminated **99.9%** of `"Definition of ..."` novelty-hacking queries (`2,664 → 3` in shard 0) and lifted PopQA to an all-time high **47.43%**; step-300 `max_steps_no_answer` dropped back to `0.00%` on NQ/Bamboogle and `0.70%` on MuSiQue (vs. `5.54%` v1 / `4.76%` v2).
   - *New Failure Discovered*: Centering $U$ across the mixed `(uid, k)` group and then multiplying by $\operatorname{sign}(A_i)$ creates a strictly positive expected bonus on Turn 2+:
     $$\mathbb{E}\big[\operatorname{sign}(A_i)\cdot (\hat{U}_{i,2} - \bar{U}_{\text{uid},2})\big] = \operatorname{Cov}\big(\operatorname{sign}(A_i),\, \hat{U}_{i,2}\big) > 0$$
     In `case_study/step_100.jsonl` on NQ $k=2$, **both** `corr=True` (`+0.046`) and `corr=False` (`+0.073`) received strictly positive mean bonuses (e.g., `UID=07a7cda3...` gave all 7/7 rollouts `+0.69..+0.87` score and `+0.13..+0.18` bonus), while stopping at $k=1$ gave `0.0`. This drove the policy to abandon 1-turn answering (step 200: `0%` 1-turn on NQ, `59.9%` `max_steps_no_answer` on MuSiQue → `36.13%`), before converging at step 300 to the exact Nash equilibrium of **99% 2-turn searches across all domains** (`65.1%` verbatim duplicate queries on NQ just to harvest the free $k=2$ bonus before answering).
   - *Fix*: Within-outcome subgroup centering (`cf_center_scope="uid_k_pos_only"` or `"uid_k_outcome"`), evaluated after GRPO `compute_advantage`, guaranteeing $\mathbb{E}[\operatorname{sign}(A_i)\cdot I^{\text{post}}_{i,k}\mid \text{uid}, k] \equiv 0$ (verified by `test_cf_attr_within_outcome_zero_covariance_bias`).
   - *Headroom Reality Check on `direct_frontier300`*: Error composition analysis on `direct_frontier300` shows duplicate-search errors account for only **2.0%–4.0%** on multi-hop domains (HotpotQA `3.7%`, 2Wiki `2.0%`, MuSiQue `4.0%`) and **5.9%–7.5%** on single-hop (NQ `7.5%`, PopQA `5.9%`), whereas **48%–75%** of multi-hop questions fail on 2+ non-duplicate searches (`wrong_2p_nodup`) and **~21%** of single-hop questions fail by stopping too early at 1 search (`wrong_1s`). Thus $k \ge 2$ ex-post attribution is a precision refinement over Frontier rather than a multi-point leap; if a clean zero-bias run still cannot beat `42.88%`, focus should pivot to scaling Frontier to 7B or bootstrapping ex-ante supervision for unannotated domains.

---

## 4. Benchmark Summary (Direct 3B, 51,713-Question 7-Domain Native Eval)

| Variant | 7-Dom Macro | 6-Dom (no Bamb) | NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | MuSiQue | Bamboogle | Avg Searches (NQ/HP/2W) | 1st-Turn Copy (HP/2W/MS) | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | --- |
| Search-R1 (paper GRPO) | 36.50% | — | — | — | — | — | — | — | — | — | — | Baseline |
| `direct_orig300` | 41.09% | 42.47% | 47.09% | 62.19% | 44.50% | 42.21% | 42.47% | 16.34% | 32.80% | 2.05 / 2.08 / 2.17 | ~100% | Done |
| `direct_post300` *(legacy stop-odds)* | 42.46% | 43.40% | 47.09% | 63.18% | 46.64% | **42.75%** | 42.17% | **18.58%** | 36.80% | — | — | Done |
| `direct_frontier300` | **42.88%** | **43.36%** | 46.34% | 62.34% | 47.30% | 42.26% | **44.77%** | 17.17% | **40.00%** | 1.53 / 1.90 / 2.11 | 25.2 / 29.0 / 16.5% | **Current SOTA** |
| `frontier_cf_poe300` (CF v1) | 41.32% | 43.14% | **47.15%** | **63.32%** | 46.13% | 42.47% | 43.21% | 16.55% | 30.40% | 1.53 / 1.88 / 2.05 | 99.7–100% | Done |
| `frontier_cf_k2p_poe300` (CF v2) | 41.33% | 42.35% | 45.18% | 62.13% | 44.11% | 42.70% | 42.29% | 17.67% | 35.20% | 1.66 / 2.02 / 2.18 | 35.6 / 22.1 / 38.1% | Done |
| `frontier_cf_signed_act_k2p300` (CF v3, mixed `uid_k`) | 40.71% | 42.02% | 45.60% | 60.63% | **47.43%** | 41.22% | 42.83% | 14.44% | 32.80% | 2.00 / 2.02 / 2.04 | 36.3 / 18.7 / 50.0% | Done *(38.68→36.13→40.71)* |
| `frontier_cf_pos_act_k2p` / `frontier_cf_outcome_act_k2p` (CF v4, zero-bias) | *Ready* | — | — | — | — | — | — | — | — | — | — | Implemented & unit-tested |

*(Full per-checkpoint progression and legacy ablations `frontier_post`, `v25_post`, `hcr`, `poe` are listed in [REPRODUCE.md](REPRODUCE.md#7-reference-benchmark-results-direct-3b-qwen25-3b-instruct).)*

---

## 5. Code Architecture & Single-Step Dataflow

### 5.1 Per-Turn Flattened `DataProto` Layout
Multi-turn trajectories are flattened into per-turn rows inside `batch: DataProto`:
- `batch.batch`: `input_ids`, `attention_mask`, `position_ids`, `responses`, `response_mask`, `old_log_probs`, `advantages`
- `batch.non_tensor_batch`:
  - `uid` — question/prompt group ID (shared across all $n=8$ GRPO rollouts)
  - `traj_uid` — trajectory ID (shared across turns of one rollout)
  - `turn_step` — integer turn index within the trajectory
  - `search_feedback` — raw `<documents>...</documents>` returned by FAISS for that turn
  - `is_action_valid`, `data_source` (`hotpotqa`, `nq`, etc.)

### 5.2 Single Training Step Execution Pipeline (`verl/trainer/ppo/evisd_ray_trainer.py`)

```mermaid
flowchart TD
    R["1. Multi-Turn Rollout<br/>(per-turn flattened DataProto)"] --> LP["2. Actor Old Log-Probs<br/>actor_rollout_wg.compute_log_prob"]
    LP --> PRE["3. Ex-Ante Frontier Teacher<br/>_score_teacher_for_step -> select_evidence<br/>-> actor_rollout_wg (on-policy OPSD)"]
    LP --> POST["4. Ex-Post CF Forward<br/>_compute_post_readiness:<br/>prepare_counterfactual_pairs<br/>-> build_counterfactual_batch (2x rows if direct_action)<br/>-> actor_rollout_wg.compute_log_prob (pad/unpad)"]
    LP --> ADV["5. GRPO Outcome Advantage<br/>compute_advantage -> base A_i"]
    POST --> CFSCORE["5b. Ex-Post Subgroup Centering<br/>compute_cf_attr_log_odds<br/>(uid_k_pos_only / uid_k_outcome using base A_i)"]
    ADV --> CFSCORE
    PRE --> FUSE["6. Unified PoE Log-Odds Fusion<br/>modulation_and_metrics (empty_gap policy)<br/>-> apply_evisd_advantage_modulation<br/>(sign_post_by_adv + single tanh + empty_gap override)"]
    CFSCORE --> FUSE
    ADV --> FUSE
    FUSE --> PPO["7. Actor PPO Update"]
```

### 5.3 Core File & Function Index

| File | Key Symbols | Responsibility |
| --- | --- | --- |
| `verl/trainer/ppo/teacher_privilege.py` | `validate_config`, `evidence_units`, `visible_documents`, `_covered`, `_title_reachable`, `select_evidence`, `modulation_and_metrics` | CPU-only dynamic frontier masking, hop reachability gating, `empty_gap` penalty policy (`search_score_policy`) |
| `verl/trainer/ppo/evisd_teacher.py` | `_extract_supporting_evidence`, `_extract_answer_aliases`, `build_evisd_teacher_batch` | Extracts gold evidence/answers and builds privileged teacher prompts (calling `select_evidence`) |
| `verl/trainer/ppo/post_readiness.py` | `validate_post_config`, `_ablate_last_observation`, `prepare_counterfactual_pairs`, `build_counterfactual_batch`, `compute_cf_attr_log_odds`, `compute_cf_attr_traj_log_odds` | Counterfactual pair extraction, empty-think-shell direct-action batching, same-doc pooling, within-outcome subgroup centering (`cf_center_scope`) + batch $\sigma_k$ scaling (+ legacy stop-odds modes) |
| `verl/trainer/ppo/evisd_utils.py` | `validate_pre_config`, `evisd_scores`, `apply_evisd_advantage_modulation` | Unified log-odds fusion (`beta * delta + sign(A) * post_log_odds`), single `tanh`, `empty_gap` override, `mod_mask` union |
| `verl/trainer/ppo/evisd_ray_trainer.py` | `_compute_post_readiness` (L92–135), `_score_teacher_for_step`, `fit` deferred CF centering & fusion block (L427–555) | Orchestrates teacher forward, padded CF forward, GRPO advantage, outcome-conditioned CF centering, fused & standalone post branches, and logging |
| `verl/trainer/config/ppo_trainer.yaml` | `algorithm.evisd`, `teacher_privilege`, `post_readiness` | Default Hydra keys (`enable_k1`, `dedup_doc_u`, `cf_direct_action`, `cf_sign_by_adv`, `cf_center_scope`, `beta_post`, `clip_post`, etc.) |
| `scripts/repro/run_direct_3b.sh` | Variant `case "$variant"` block & `--check` preflight | Portable 8-GPU launcher & zero-GPU Hydra + validator preflight |
| `scripts/diagnose_counterfactual_tool_attr_v2.py` | `score_direct_action_counterfactual`, `score_full_response_counterfactual`, `score_stop_odds_ref` | 1-GPU offline diagnostic comparing AUC of candidate ex-post signals before spending 8-GPU training budget |
| `tests/test_cf_attr_poe.py` | `test_ablate_last_observation`, `test_cf_attr_direct_action_and_outcome_signed`, etc. | CPU-only unit & numerical regression tests for CF attribution, BPE boundaries, and 4-quadrant sign ordering |

---

## 6. Agent Modification Cookbook

Use this quick checklist when modifying or extending the method:

1. **Modifying Ex-Ante Frontier Privilege** (coverage criteria, hop-gating heuristics, empty-gap behavior):
   - Edit `_covered`, `_title_reachable`, `select_evidence`, or `modulation_and_metrics` in `verl/trainer/ppo/teacher_privilege.py`.
   - Run `CUDA_VISIBLE_DEVICES="" python tests/test_dyn_frontier_sanity.py` and `tests/test_cf_attr_poe.py`.
2. **Modifying Ex-Post Counterfactual Attribution** (ablation operator, target span, pooling, or normalization):
   - Edit `_ablate_last_observation`, `prepare_counterfactual_pairs`, `build_counterfactual_batch`, or `compute_cf_attr_log_odds` in `verl/trainer/ppo/post_readiness.py`.
   - Update `validate_post_config` if adding constraints; add unit tests in `tests/test_cf_attr_poe.py`.
   - **Strongly recommended**: test any new ex-post scoring formula offline first with `scripts/diagnose_counterfactual_tool_attr_v2.py` (1× L40S, ~3 min) to confirm AUC improvement before 8×H100 training.
3. **Modifying Fusion / Sign Alignment**:
   - Edit `evisd_scores` and `apply_evisd_advantage_modulation` in `verl/trainer/ppo/evisd_utils.py`.
   - **Do not forget the standalone post-only branch** at `verl/trainer/ppo/evisd_ray_trainer.py` (around lines 518–527, used when `algorithm.evisd.enable=False` / `use_teacher=False`).
4. **Adding a New Hydra Flag or Experiment Variant** (4-file sync):
   1. Add default key in `verl/trainer/config/ppo_trainer.yaml`.
   2. Validate it in `validate_pre_config` / `validate_post_config` / `validate_config`.
   3. Thread it through `verl/trainer/ppo/evisd_ray_trainer.py`.
   4. Add a preset case in `scripts/repro/run_direct_3b.sh`.
5. **CPU-Only Local Verification (before submitting to GPU)**:
   ```bash
   export PYTHONPATH="$PWD"
   CUDA_VISIBLE_DEVICES="" python tests/test_cf_attr_poe.py
   CUDA_VISIBLE_DEVICES="" python tests/test_post_readiness_sanity.py --cpu-only
   CUDA_VISIBLE_DEVICES="" python tests/test_poe_log_ratio.py
   bash -n scripts/repro/run_direct_3b.sh
   bash scripts/repro/run_direct_3b.sh frontier_cf_signed_act_k2p --check
   ```
   *(Note: `scripts/repro/run_direct_3b.sh --check` gracefully skips GPU-only `vllm._C` / `flash_attn_2_cuda` imports on CPU-only devboxes while still running full Hydra composition, all 3 validators, and tokenizer boundary checks.)*

---

## 7. Monitoring Metrics, Behavioral Red Lines & Subtle Gotchas

### 7.1 Training-Time Metrics to Watch
- **Ex-Ante (`dyn_priv/*`)**:
  - `reachable_ratio_mean_t0` vs. `reachable_ratio_mean_later`: confirms hop gating holds back later hops at Turn 0.
  - `empty_gap_search_ratio` / `penalized_search_ratio`: should decrease over training as early stopping improves.
  - `fallback_ratio`: spikes indicate entity/title matching mismatch.
- **Ex-Post (`post_readiness/*`)**:
  - `cf_u_k1_mean` & `cf_i_post_k1_abs_mean`: must remain strictly `0.0` when `enable_k1=False`.
  - `cf_u_k2_mean`, `cf_sigma_k2`, `cf_i_post_k2_abs_mean`: verify healthy non-collapsed, non-saturated signal scale (~0.1–0.5).
  - `cf_signed_i_post_mean`: **must stay near `0.0`** under `uid_k_pos_only` / `uid_k_outcome` (a sustained positive value indicates covariance search-inflation bias!).
  - `cf_pos_subgroup_ratio` / `cf_neg_subgroup_ratio`: fraction of `(uid, k)` groups with an active ($\ge 2$) positive/negative outcome subgroup.
  - `cf_direct_action_len_mean`: should be ~5–25 tokens (confirming scoring hits only `<search>`/`<answer>`, not long `<think>` traces).
  - `cf_dedup_same_doc_group_ratio` vs. `cf_dedup_contrast_group_ratio`: fraction of `(uid, k)` groups producing cross-document contrast.
  - `valid_turn_ratio`, `avg_turns/nq`, `avg_turns/hotpotqa`.
- **Fusion (`evisd/*`)**:
  - `bonus_abs_mean` (bounded by $\lambda |A_i|$), `modulation_token_ratio`, `teacher_student_gap_mean`.

### 7.2 Evaluation Behavioral Red Lines (Never Judge by EM Alone!)
1. **Multi-hop 1st-Turn Question Copy Rate**: Healthy range **15%–40%**; rebounding to >80% indicates $k=1$ collapse.
2. **Duplicate Search Rate**: Checks whether ex-post attribution suppresses redundant queries.
3. **Single-Hop vs. Multi-Hop Search Depth Split**: Healthy pattern is NQ ~1.5 searches vs. HotpotQA/2Wiki ~1.9–2.1 searches.
4. **Timeout No-Answer Rate (`max_steps_no_answer`)**: Spikes (>2%–5% on MuSiQue/2Wiki) signal reward hacking or poison-search sign inversion.

### 7.3 Nine Subtle Implementation Gotchas

> [!WARNING]
> Violating any of the invariants below can silently corrupt credit assignment or crash FSDP workers.

1. **Disjoint Token Masks Merged by Union (`mod_mask = torch.maximum(mod_mask, post_mask)`)**:
   - Ex-ante `build_evisd_action_mask` covers `<search>` and `<answer>` spans; ex-post `post_log_odds` writes **only** to interior query tokens of `<search>` (`_query_span`, excluding tags, `<think>`, and `<answer>`).
   - `evisd_utils.py` takes the union of `mod_mask` and `(effective_post_log_odds != 0)` so unannotated questions (NQ/PopQA/TriviaQA) or unmodulated turns never zero out ex-post credit.
2. **`empty_gap` Penalty Strictly Overrides `post_log_odds`**:
   - In `evisd_utils.py:evisd_scores`, `torch.where(search_score_policy < 0, -1.0, scores)` runs **after** `tanh(beta * delta + effective_post_log_odds)`. Once all gold evidence is covered, any extra search is hard-penalized to `-1.0` regardless of its counterfactual score—preventing the policy from refusing to stop just to farm ex-post bonus.
3. **`cf_direct_action=True` Requires 2× Packed Rows (Cannot Reuse `old_log_probs`)**:
   - When `direct_action=False`, the factual log-prob reuses rollout `old_log_probs[pair.next_row]` (1× forward).
   - When `direct_action=True`, replacing `<think>` with `DIRECT_ACT_SHELL` changes the conditioning context, so `build_counterfactual_batch` packs **Row `2*idx` (factual + shell)** and **Row `2*idx+1` (ablated + shell)** together for `actor_rollout_wg.compute_log_prob`.
4. **One-Character Shell Difference (Qwen2.5 BPE Boundary)**:
   - Legacy stop-odds uses `DEFAULT_SHELL = "<think>\n\n</think>\n<"` (probing next token `search` vs. `answer`).
   - Direct-action CF uses `DIRECT_ACT_SHELL = "<think>\n\n</think>\n"` (**no trailing `<`**), keeping `<search>` / `<answer>` intact so Qwen2.5 BPE does not split the opening tag.
5. **Tag-Preserving Ablation & Missing-`<think>` Tolerance**:
   - `_ablate_last_observation` empties the inner text (`<documents></documents>`) instead of deleting the tags, preserving turn structure.
   - `direct_action=True` extracts the action via `ACTION_SPAN = r"<(search|answer)>.*?</\1>"` (requiring exactly one match), seamlessly handling turns where the model omits `<think>`.
6. **Group Mean vs. Batch Step Std (Never Use Within-Group Std!)**:
   - Mean subtraction is per `(uid, k)` group (singletons skipped → `0.0`), whereas division uses the **batch-wide** std `step_sigma[k]`. Using within-group std turns every 2-sample group into $\pm 1$ regardless of signal magnitude, massively amplifying noise.
7. **On-Policy Actor vs. Frozen Ref Worker Split**:
   - `cf_attr_poe` / `cf_attr_traj_poe` call **`actor_rollout_wg.compute_log_prob`** (on-policy self-intervention).
   - Legacy stop-odds modes (`group_zscore_mult`, `regime_aware_additive`, `hcr_turn_reweight`, `poe_log_ratio`) call **`ref_policy_wg.compute_post_readiness`** (frozen ref).
8. **Duplicate Per-Turn Rows & FSDP Divisibility**:
   - Always scatter `log_odds` across **all** indices in `pair.search_rows` (not just `search_rows[0]`).
   - Always wrap `cf_batch` with `pad_dataproto_to_divisor(..., world_size)` and `unpad_dataproto(..., pad_size)` before/after `actor_rollout_wg.compute_log_prob`.
9. **Never Center Across Mixed Outcomes Before Multiplying by $\operatorname{sign}(A_i)$**:
   - `_compute_post_readiness` runs before `compute_advantage` so the GPU forward pass overlaps cleanly, **not** because `compute_cf_attr_log_odds` can ignore `advantages`. Whenever `cf_center_scope != "uid_k"`, `_compute_post_readiness` returns `(pairs, cf_lp, attempted_turns, source_attempts)` and `evisd_ray_trainer.py` resolves `compute_cf_attr_log_odds(..., advantages=base_advantages)` immediately after `compute_advantage`. Always assert `post_readiness/cf_signed_i_post_mean ≈ 0` in tests and training logs.
