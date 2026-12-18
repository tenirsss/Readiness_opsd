# Method & Developer Architecture Guide (`Readiness_opsd`)

> **Companion to [REPRODUCE.md](REPRODUCE.md)**: `REPRODUCE.md` covers environment setup, Docker image (`browse:1.0`), datasets, training/evaluation launch commands, and pending TODOs. This document (`METHOD.md`) gives a fresh researcher or coding agent everything needed to **understand the current method, mathematical formulation, empirical lessons, and exact code entry points**—and start modifying/iterating immediately after `git clone`.

---

## 1. Problem & Design Philosophy

Multi-turn search-augmented RL agents (e.g., Search-R1 + GRPO) suffer from severe **turn-level credit assignment** ambiguity: a trajectory receives only a single terminal EM reward $R \in \{0, 1\}$, so helpful searches, redundant searches, and misleading ("poison") searches inside the same trajectory all inherit the same scalar advantage $A_i$.

Static **On-Policy Self-Distillation (EviSD / static OPSD)** injects all gold supporting evidence into a privileged teacher prompt at every turn, raising 7-domain macro EM from ~36.5% to **41.09%**, yet introduces two structural bottlenecks:
1. **Ex-Ante Perspective Lag**: Showing already-retrieved or future-hop evidence at Turn 1 encourages copying the raw multi-hop question verbatim (~100% 1st-turn copy rate) and fails to penalize redundant searches once all evidence is already covered.
2. **No Ex-Post Feedback on Retrieval Utility**: On unannotated single-hop/open-domain queries (NQ / TriviaQA / PopQA) or Turn $\ge 2$ searches where the model actually observes retrieved documents $o_k$, ex-ante teacher guidance cannot judge whether $o_k$ causally helped or misled the next step.

Our current framework (**Complementary Self-Interventional EviSD**, latest Wave 3 variant `frontier_cf_comp`) addresses both on **strictly non-overlapping supervision regimes** with a single unified bounded modulation:
- **Ex-Ante (Annotated Regime, $\mathcal{E}^* \ne \varnothing$) — Dynamic Frontier OPSD**: Dynamically prunes already-covered evidence, gates remaining evidence by hop reachability, and hard-penalizes searching when the evidence gap is empty. Owns annotated multi-hop decomposition and early-stopping without interference.
- **Ex-Post (Unannotated Regime, $\mathcal{E}^* = \varnothing$, $k \ge 2$) — Direct-Action Counterfactual Self-Attribution**: Uses the on-policy actor itself to ablate $o_k$ and estimate the Controlled Direct Effect (CDE) on the pure next-step action (`<search>` / `<answer>`), denoised by Rao-Blackwell same-document pooling, centered strictly within winning rollouts (`cf_center_scope=uid_k_pos_only`, guaranteeing zero covariance bias), and scaled by a **single global batch std $\sigma$** (`cf_scale_scope=global`) so low-utility late turns naturally decay without hardcoding `max_k`.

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
4. **Within-Outcome Subgroup Centering + Global Batch Scaling (`compute_cf_attr_log_odds`, `cf_center_scope`, `cf_scale_scope`)**:
   - **Zero-Bias Invariant (`cf_center_scope`)**: Centering across a *mixed* `(uid, k)` group (legacy `uid_k`) before multiplying by $\operatorname{sign}(A_i)$ leaks a strictly positive covariance shift $\operatorname{Cov}(\operatorname{sign}(A_i), \hat{U}_{i,k}) > 0$ (Lesson 7). Centering strictly within same-outcome subgroups (`uid_k_pos_only` for winning trajectories $A_i > 0$, or `uid_k_outcome` for both) guarantees $\mathbb{E}[\operatorname{sign}(A_i)\cdot I^{\text{post}}_{i,k} \mid \text{uid}, k] \equiv 0$.
   - **Global Scale Invariant (`cf_scale_scope="global"`)**: Dividing each turn $k$ by its own per-step `step_sigma[k]` (legacy `per_step`) artificially amplifies tiny late-turn noise (`u_k3 = 0.123` stretched into `|i_k3| = 0.146 > |i_k2| = 0.130`; Lesson 8). Using a **single batch-wide standard deviation $\sigma$** across all retained $k \ge 2$ turns lets low-utility late turns decay smoothly without hardcoding any maximum turn cutoff:

$$I^{\text{post}}_{i,k} = \beta_{\text{post}} \cdot \operatorname{clip}\!\left(\frac{\hat{U}_{i,k} - \bar{U}_{G}}{\sigma + \epsilon},\; -c,\; c\right)$$

where $\bar{U}_{G}$ is the subgroup mean, $\sigma$ is the global batch std of $\hat{U}$ (defaults: $\beta_{\text{post}}=0.45$, $c=3.0$, $\epsilon=10^{-6}$). $I^{\text{post}}_{i,k}$ is written **only** onto the interior query tokens of turn $k$'s `<search>...</search>` (`_query_span`).
5. **Non-Overlapping Complementary Routing (`cf_unannotated_only=True`)**:
   - When privileged frontier annotations exist ($\mathcal{E}^* \ne \varnothing$) and already suppress a suboptimal search ($\Delta^{\text{pre}} < 0$), adding any zero-mean unsupervised proxy $I^{\text{post}}$ inside $\tanh(\beta_{\text{pre}}\Delta^{\text{pre}} + I^{\text{post}})$ strictly weakens suppression by Jensen's inequality ($\tanh$ is strictly convex on $\mathbb{R}_-$; empirically 25%–31% of winning HotpotQA turns were lifted at step 200; Lesson 8).
   - Setting `cf_unannotated_only=True` skips annotated turns directly inside `prepare_counterfactual_pairs` (also cutting CF GPU forward compute by ~55%), yielding the clean complementary rule:

$$\hat{A}_{i,k,t} = A_i + \lambda\,|A_i|\,s_{i,k,t}\cdot m_{i,k,t}, \qquad s_{i,k,t} = \begin{cases} \tanh\!\big(\beta_{\text{pre}}\,\Delta^{\text{pre}}_{i,k,t}\big) & \text{if } \mathcal{E}^* \ne \varnothing \;\text{(Ex-Ante Frontier; }-1\text{ on empty gap)} \\[4pt] \tanh\!\big(I^{\text{post}}_{i,k,t}\big)\cdot \mathbb{I}[A_i > 0,\, k \ge 2] & \text{if } \mathcal{E}^* = \varnothing \;\text{(Ex-Post Direct-Action CDE)} \end{cases}$$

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
   - *Headroom Reality Check on `direct_frontier300`*: Error composition analysis on `direct_frontier300` shows duplicate-search errors account for only **2.0%–4.0%** on multi-hop domains and **5.9%–7.5%** on single-hop, whereas **48%–75%** of multi-hop questions fail on 2+ non-duplicate searches (`wrong_2p_nodup`) and **~21%** of single-hop questions fail by stopping too early at 1 search (`wrong_1s`).
8. **Wave 2 (3B & 7B) Validation + Two Remaining Micro-Bottlenecks (`step_sigma[k]` Amplification & Pre/Post Overlap)**
   - *Verified Wins (`uid_k_pos_only` = 4/4 positive gains)*:
     - Zero-bias `uid_k_pos_only` beat mixed `uid_k` across **every** model × config pair (`cf_signed_i_post_mean ∈ [-0.0009, +0.0002]`):
       - **3B standalone post**: `40.56% → 41.66%` (`+1.10 pp`, beating `orig 41.09%` with zero Frontier annotations!).
       - **3B full**: `40.71% → 42.10%` (`+1.39 pp`, beating `frontier300` on ALL 3 single-hop domains: NQ `46.95%`, TriviaQA `62.67%`, PopQA **`47.80%`** all-time 3B #1!).
       - **7B standalone post**: `44.30% → 45.44%` (`+1.14 pp`, 6-dom **`46.35%`** all-time 7B #1, NQ **`50.14%`**, 2Wiki **`47.76%`**, cutting 7B `orig` NQ dup rate **6.4×** from `76.5%` to `11.9%`!).
       - **7B full**: `45.70% → 45.91%` (`+0.21 pp`, **`+0.85 pp`** over `7B orig 45.06%`, MuSiQue **`21.56%`**, Bamboogle **`46.40%`**!).
   - *Two Remaining Bottlenecks Isolated by Deep Diagnostics*:
     1. **Late-Turn Per-Step Std Amplification**: Because `step_sigma[k]` normalized each turn independently, weak $k=3$ utility (`u_k3 = 0.123` vs `u_k2 = 0.340` on 7B; `3B |i_k3| = 0.150 > |i_k2| = 0.086`) got inflated to equal or larger modulation than $k=2$, pushing 3B into `9.9%–14.9%` MuSiQue timeouts and drifting 7B single-hop turns (`1.53 → 2.31` between steps 200 and 300). **Fix**: `cf_scale_scope="global"` (delete per-step scaling).
     2. **Mid-Training Pre/Post Conflict on Annotated HotpotQA**: In `case_study/step_200.jsonl`, **25.0% (3B) / 31.2% (7B)** of winning HotpotQA `delta_pre < 0` turns were lifted by `I_post` (16%–20% sign-flipped positive), contributing to 3B Turn-1 copy collapse (`94%–96%`, 2Wiki `-3.25 pp`) and 7B Frontier single-hop over-rewriting (`NQ dup 33.2%`, 6-dom `45.83%` vs standalone `cf_pos 46.35%`). **Fix**: `cf_unannotated_only=True` (non-overlapping complementary routing; variant `frontier_cf_comp`).
     3. **7B Not Yet Converged at 300 Steps**: Both 7B Wave 2 models gained **`+0.85 to +0.89 pp`** from step 200 → 300 with healthy entropy (`0.167–0.192`), motivating 400-step Wave 3 training on 7B (`frontier_cf_comp`, `frontier`, `cf_comp`, and resumed `7B orig`).
9. **Wave 3 & Wave 4 Closing Ablations (2026-12-16 ~ 12-18): Motivation, Zero-Annotation Gain & Positive-Subgroup Asymmetry Proven**
   - *Static EviSD Has Zero Net Gain Over Same-Protocol GRPO*: `3B orig` (`41.09%`) ties `3B grpo_base` (`41.09%`, M6 `42.07%`), and `7B orig` (`45.06%@300 → 44.00%@400`, 3.00-turn collapse) trails or barely matches `7B grpo_base` (`45.72%@200 / 44.55%@300`), confirming that naive static privileged evidence fails without dynamic frontier & ex-post credit.
   - *Zero-Annotation Ex-Post Net Gain (`W4-T9: 3B grpo_cf_comp`)*: Turning off Ex-Ante privilege completely (`evisd.enable=False, cf_unannotated_only=False`) still lifts pure GRPO by **`+1.00 pp` Macro 6** (`42.07% → 43.07%`, Macro 7 `+0.62 pp`: 2Wiki `+2.29`, TriviaQA `+1.61`, NQ `+1.22`), proving standalone annotation-free value.
   - *Why `uid_k_pos_only` Beats Symmetric `uid_k_outcome` (`W4-T10`: `41.38%` vs `W3-T1`: `43.01%`, **`+1.63 pp`**)*: Centering negative rollouts ($A_i < 0$) separately introduces attribution ambiguity on wrong trajectories (a high-$U$ document may be a correct intermediate hop whose trajectory failed at the final answer step rather than a poison doc). Mid-training Valid Answer rate of `uid_k_outcome` dropped to **`73.89%`** at step 200 (2Wiki `35.92%`), whereas `uid_k_pos_only` held **`99.61%–100%`** valid answers and swept all 7/7 domains over `grpo_base`.
10. **Wave 4 Direct KL Self-Distillation vs. Outcome-Anchored Bounded Modulation (4/4 Cross-Scale, Cross-Benchmark Verdict)**
    - *Hypothesis Tested*: Replacing the EviSD bounded modulation shell (`A + λ|A|tanh(·)`) with direct on-policy KL self-distillation (`df_fkl_cf`, `df_fkl_pos_cf`, `df_rkl`, `df_rkl_cf`, unlocking gradients on `A_i = 0` all-wrong groups).
    - *4/4 Unanimous Empirical Verdict*: Direct KL lost on **every** scale and benchmark:
      - **Wiki-18 3B**: v1 `df_fkl_cf (0.25)` exploded entropy (`0.48–0.62`, `@100=0.348`, stopped); `df_fkl_pos_cf (0.05)` `@300 = 41.92%`; `df_rkl_cf (0.05)` suffered double entropy collapse (`0.069`) → `@300 = 40.22%`; pure `df_rkl` (no CF) `@300 = 40.85%` (M6 `42.46%`) — all well below bounded **`frontier_cf_comp` (`43.01%`, M6 `44.04%`)**.
      - **Wiki-18 7B**: `df_rkl_cf` `@300 = 45.24% / @400 = 44.80%` (entropy collapsed to `0.089` and Valid Ans dropped to **`77.37%–96.53%`**) vs. bounded **`cf_comp` (`47.10%`)** & **`frontier_cf_comp` (`46.77%`, 2.22 turns, Valid `99.9%–100%`)**.
      - **BrowseComp-Plus 4B & 9B (Qwen3-32B Judge)**: `frontier_rkl` collapsed compliance (`Exp` down to `21.3%` on 4B and `14.7%` on 9B) and scored `20.67 / 20.00 / 16.67%` (4B) and `29.33 / 16.67 / 16.67%` (9B), whereas bounded **`frontier_opsd`** achieved **`23.33 / 22.67 / 22.67%`** (4B) and **`36.67 / 28.00 / 20.00%`** (9B) — sweeping **7/7** checkpoints over Dense GRPO.
    - *Takeaway*: Outcome-blind token KL on noisy same-model partial-evidence prefixes destroys format compliance and entropy balance. Outcome-anchored bounded reweighting (`λ|A|tanh(·)`) acts as a ZPD safety valve that preserves `99%+` compliance and yields the strongest accuracy across all scales.

---

## 4. Benchmark Summary (All Verified Final Results, 2026-12-18)

### 4.1 Track A: Wiki-18 7-Domain Native Eval (51,713 Questions, Qwen2.5-3B / 7B-Instruct)

| Scale | Variant | 7-Dom Macro | 6-Dom (no Bamb) | NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | MuSiQue | Bamboogle | Avg Searches / Valid% | Status |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| 3B | Search-R1 (paper GRPO) | 36.50% | — | — | — | — | — | — | — | — | — | Paper Ref |
| 3B | `grpo_base300` (W4-T8, pure GRPO) | 41.09% | 42.07% | 45.84% | 61.47% | 46.33% | 41.77% | 41.48% | 15.56% | 35.20% | 2.15 / 88.5–99.1% | Done |
| 3B | `orig300` (static EviSD) | 41.09% | 42.47% | 47.09% | 62.19% | 44.50% | 42.21% | 42.47% | 16.34% | 32.80% | 2.05–2.17 / — | Done |
| 3B | `grpo_cf_comp300` (W4-T9, zero-annot CF) | 41.71% | 43.07% | 47.06% | 63.08% | 46.04% | 42.48% | 43.77% | 15.97% | 33.60% | 2.31 / 85.1–99.8% | Done |
| 3B | `cf_comp300` (W3-T5, static pre + CF) | 41.85% | 43.50% | 47.87% | 63.11% | 46.13% | **42.92%** | 43.07% | 17.87% | 32.00% | 2.08 / 88.8–99.3% | Done |
| 3B | `frontier300` (dynamic pre only) | 42.88% | 43.36% | 46.34% | 62.34% | 47.30% | 42.26% | 44.77% | 17.17% | **40.00%** | 1.53–2.11 / — | Done |
| 3B | **`frontier_cf_comp300` (W3-T1, Main)** | **43.01%** | **44.04%** | **48.03%** | **63.13%** | 47.16% | 42.09% | **45.91%** | **17.91%** | 36.80% | **2.09 / 99.6–100%** | **3B SOTA (7/7 > GRPO)** |
| 3B | `frontier_cf_outcome_comp300` (W4-T10) | 41.38% | 42.41% | 46.57% | 61.88% | 46.79% | 41.12% | 42.37% | 15.72% | 35.20% | 1.93 / 95.9–99.8% | Done (`uid_k_outcome`) |
| 3B | `df_fkl_pos_cf300` (W4-T4, FKL-Pos+CF) | 41.92% | 42.77% | 46.5% | 61.9% | 45.5% | 42.8% | 43.4% | 16.6% | 36.8% | 2.09 / 81.2–99.6% | Done (KL ablation) |
| 3B | `df_rkl300` (W4-T7, pure RKL, no CF) | 40.85% | 42.46% | — | — | — | — | — | — | — | 2.06 / — | Done (KL ablation) |
| 3B | `df_rkl_cf300` (W4-T3, RKL+CF) | 40.22% | 41.33% | 45.6% | 59.4% | 44.9% | 40.0% | 41.9% | 16.3% | 33.6% | 1.69 / 93.5–98.8% | Done (KL ablation) |
| 7B | `grpo_base` `@200` / `@300` (W4-T5) | 45.72% / 44.55% | 45.07% (`@200`) | 48.3% | 65.4% | 44.9% | 45.9% | 45.2% | 20.8% | **49.6%** (`@200`) | 2.02 / 92.3–99.3% | Done (pure GRPO) |
| 7B | `orig` `@300` / `@400` (W1/W3) | 45.06% / 44.00% | 45.64% / 44.94% | 49.20% / 48.53% | 64.42% / 64.89% | 46.79% / 45.80% | 46.48% / 45.78% | 46.97% / 44.40% | 19.98% / 20.23% | 41.60% / 38.40% | 2.94→3.00 / 99.7–100% | Done (`@400` collapsed) |
| 7B | `frontier` `@300` / `@400` (W3) | 45.76% / 46.79% | 46.19% / 46.85% | 49.31% / 50.03% | 66.06% / 66.52% | 48.03% / 47.98% | 45.60% / 47.05% | 48.08% / 48.85% | 20.07% / 20.69% | 43.20% / 46.40% | 2.25→2.95 / 83.6→100% | Done |
| 7B | **`cf_comp` `@300` / `@400` (W3-T6)** | **47.10%** / 46.75% | **47.08%** / 46.81% | **50.58%** / 50.42% | **67.06%** / 65.67% | 47.89% / 48.30% | 46.79% / 46.54% | **49.71%** / 48.82% | 20.44% / 21.10% | 47.20% / 46.40% | 2.46→3.00 / **99.9–100%** | **7B Peak EM SOTA** |
| 7B | **`frontier_cf_comp` `@300` / `@400` (W3)** | **46.77%** / 46.05% | 46.43% / 46.52% | 49.28% / 50.39% | 65.12% / 66.43% | 47.68% / 48.78% | **47.39%** / 47.22% | 46.38% / 45.68% | **22.71%** / 20.65% | **48.80%** / 43.20% | **2.22→2.40** / 96.2–100% | **Best Eff + Anti-Collapse** |
| 7B | `df_rkl_cf` `@300` / `@400` (W4-T6) | 45.24% / 44.80% | 45.32% / 45.20% | 47.73% / 46.48% | 64.85% / 65.84% | 45.69% / **49.07%** | 45.01% / 46.29% | 47.90% / 43.21% | 20.73% / 20.31% | 44.80% / 42.40% | 1.83→2.00 / 77.4–99.5% | Done (KL ablation) |

*(Note: `W4-T11` running `3B frontier_cf_comp` under Search-R1 official budget `BS=512, n=5, 350 steps` is currently in progress: `val/hotpotqa @50=0.400 → @100=0.466 → @150=0.474`. Legacy Wave 1/2 runs and full per-checkpoint progression are listed in [REPRODUCE.md](REPRODUCE.md#7-reference-benchmark-results-direct-3b-7b--browsecomp-plus).)*

### 4.2 Track B: BrowseComp-Plus Long-Horizon Search (`seed42_680_150`, 150 Test Questions, Qwen3-Embedding-8B + 14-Turn 20k + Qwen3-32B Judge)

| Model | Method | `@0` (Bare) | `@30` | `@60` | `@90` | `@120` | Summary |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3.5-4B | Dense GRPO | 16.00% | 20.67% | 22.00% | 10.00% *(collapse)* | 15.33% | Baseline |
| Qwen3.5-4B | **`frontier_opsd` (Bounded Main)** | 16.00% | **23.33%** *(+2.66)* | **22.67%** *(+0.67; 5.57 vs 7.50t)* | **22.67%** *(+12.67; 2.63t)* | **16.00%** *(+0.67)* | **4/4 Win vs GRPO** |
| Qwen3.5-4B | `frontier_rkl` (DF-RKL, 0.05) | 16.00% | 20.67% | 20.00% *(Exp 24.0%)* | 16.67% *(Exp 21.3%)* | — | Compliance collapsed |
| Qwen3.5-9B | Dense GRPO | 18.00% | 36.00% | 22.00% | 18.67% | — | Baseline |
| Qwen3.5-9B | **`frontier_opsd` (Bounded Main)** | 18.00% | **36.67%** *(+0.67; EM +2.00)* | **28.00%** *(+6.00; 4.81 vs 6.08t)* | **20.00%** *(+1.33)* | — | **3/3 Win vs GRPO** |
| Qwen3.5-9B | `frontier_rkl` (DF-RKL, 0.05) | 18.00% | 29.33% | 16.67% *(Exp 14.7%)* | 16.67% *(Exp 16.7%)* | — | Compliance collapsed |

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
| `verl/trainer/ppo/post_readiness.py` | `validate_post_config`, `_ablate_last_observation`, `_row_has_supporting_evidence`, `prepare_counterfactual_pairs`, `build_counterfactual_batch`, `compute_cf_attr_log_odds`, `compute_cf_attr_traj_log_odds` | Counterfactual pair extraction (with optional `unannotated_only`), empty-think-shell direct-action batching, same-doc pooling, within-outcome subgroup centering (`cf_center_scope`) + global/per-step scaling (`cf_scale_scope`) |
| `verl/trainer/ppo/evisd_utils.py` | `validate_pre_config`, `evisd_scores`, `apply_evisd_advantage_modulation` | Unified log-odds fusion (`beta * delta + sign(A) * post_log_odds`), single `tanh`, `empty_gap` override, `mod_mask` union |
| `verl/trainer/ppo/evisd_ray_trainer.py` | `_compute_post_readiness` (L92–140), `_score_teacher_for_step`, `fit` deferred CF centering & fusion block (L427–555) | Orchestrates teacher forward (`privilege_stats`), padded CF forward, GRPO advantage, outcome-conditioned CF centering, fused & standalone post branches, and logging |
| `verl/trainer/config/ppo_trainer.yaml` | `algorithm.evisd`, `teacher_privilege`, `post_readiness` | Default Hydra keys (`enable_k1`, `dedup_doc_u`, `cf_direct_action`, `cf_sign_by_adv`, `cf_center_scope`, `cf_scale_scope`, `cf_unannotated_only`, `beta_post`, `clip_post`, etc.) |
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
  - `cf_u_k2_mean`, `cf_u_k3_mean`, `cf_global_sigma`, `cf_i_post_k2_abs_mean`, `cf_i_post_k3_abs_mean`: verify healthy non-collapsed, non-saturated signal scale (~0.1–0.5) and under `cf_scale_scope=global` that low-utility `k=3` naturally decays below `k=2`.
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
