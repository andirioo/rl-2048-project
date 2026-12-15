# Team results

Every configuration in `configs/` was trained with 3 training seeds (42, 7, 123) and evaluated with
`evaluate.py` on the same 100 games (evaluation seed 2026, greedy play). Each config file is unchanged except
`seed` and `total_steps`.

Simple baselines on the same 100 games: random moves **1,041**, greedy (best immediate merge) **2,073**.

## 20k training moves (course default)

| Config | Who | What | Mean score (3 seeds) | Seed range | 512 reached | 1024 reached |
|---|---|---|---|---|---|---|
| `configs/strategic_ddqn_softmax.json` | Kay Zin + Sandi John | Double DQN + softmax + strategic reward | **2,360** | 2,311–2,430 | 6.3% | 0.0% |
| `configs/dqn_mlp.json` | Sandi John | DQN, MLP, log2 input | **2,281** | 2,209–2,426 | 2.7% | 0.0% |
| `configs/strategic_ddqn_mlp.json` | Sandi John + Kay Zin | Double DQN + cosine ε + strategic reward, MLP | **2,198** | 1,806–2,667 | 5.7% | 0.0% |
| `configs/strategic_dqn.json` | Sandi John + Kay Zin | Double DQN + cosine ε + strategic reward | **2,133** | 1,698–2,487 | 5.7% | 0.0% |
| `configs/student.json` | Uihyeon Kim | A2C, MLP, log2 input, reward × 0.01 | **1,994** | 794–2,980 | 6.0% | 0.0% |
| `configs/reinforce.json` | starter | REINFORCE, MLP, log2 input | **1,827** | 786–2,409 | 2.7% | 0.0% |
| `configs/ddqn_softmax.json` | Kay Zin | Double DQN + softmax exploration | **1,725** | 1,626–1,842 | 0.3% | 0.0% |
| `configs/dqn_standard.json` | starter | DQN, CNN, one-hot input, score reward | **1,705** | 1,350–1,970 | 0.7% | 0.0% |
| `configs/ddqn_linear.json` | Kay Zin | Double DQN | **1,680** | 1,535–1,829 | 0.7% | 0.0% |
| `configs/ddqn_cosine.json` | Kay Zin | Double DQN + cosine ε | **1,613** | 1,498–1,706 | 0.0% | 0.0% |
| `configs/student_strategic.json` | Uihyeon Kim + Sandi John | A2C + strategic reward, CNN, one-hot input | **1,362** | 671–2,070 | 1.7% | 0.0% |

## 100k training moves

| Config | Who | What | Mean score (3 seeds) | Seed range | 512 reached | 1024 reached |
|---|---|---|---|---|---|---|
| `configs/strategic_ddqn_softmax.json` | Kay Zin + Sandi John | Double DQN + softmax + strategic reward | **4,446** | 3,571–6,136 | 34.0% | 1.3% |
| `configs/ddqn_softmax.json` | Kay Zin | Double DQN + softmax exploration | **3,364** | 2,347–4,300 | 22.7% | 0.0% |
| `configs/strategic_dqn.json` | Sandi John + Kay Zin | Double DQN + cosine ε + strategic reward | **3,356** | 3,058–3,898 | 18.0% | 0.7% |
| `configs/student_strategic.json` | Uihyeon Kim + Sandi John | A2C + strategic reward, CNN, one-hot input | **2,635** | 2,414–2,874 | 7.7% | 0.0% |
| `configs/student.json` | Uihyeon Kim | A2C, MLP, log2 input, reward × 0.01 | **2,411** | 2,235–2,592 | 3.7% | 0.0% |
| `configs/dqn_mlp.json` | Sandi John | DQN, MLP, log2 input | **2,173** | 2,117–2,207 | 2.7% | 0.0% |
| `configs/strategic_ddqn_mlp.json` | Sandi John + Kay Zin | Double DQN + cosine ε + strategic reward, MLP | **2,140** | 1,484–2,489 | 5.3% | 0.0% |
| `configs/dqn_standard.json` | starter | DQN, CNN, one-hot input, score reward | **1,832** | 1,701–1,921 | 1.0% | 0.0% |
| `configs/ddqn_cosine.json` | Kay Zin | Double DQN + cosine ε | **1,816** | 1,681–1,926 | 1.7% | 0.0% |
| `configs/ddqn_linear.json` | Kay Zin | Double DQN | **1,671** | 1,624–1,719 | 0.7% | 0.0% |
| `configs/reinforce.json` | starter | REINFORCE, MLP, log2 input | **1,384** | 871–2,411 | 1.0% | 0.0% |

## Q-value check (100k moves, `measure_q_bias.py`)

Predicted Q(s, a) for the move played vs. the discounted reward actually received afterwards, on the 100 test games:

| Config | Mean predicted Q | Mean real return | (predicted − real) / real |
|---|---|---|---|
| `configs/dqn_standard.json` | 300 | 637 | -53% |
| `configs/ddqn_linear.json` | 293 | 597 | -51% |

Both networks underestimate, so Double DQN (which only lowers estimates) has nothing to correct in 2048.

## Reproduce one run

```bash
python train.py --config configs/strategic_ddqn_softmax.json --steps 100000 --output outputs/combo_100k
python evaluate.py --checkpoint outputs/combo_100k/final.pt --output outputs/combo_100k_eval
python measure_q_bias.py --checkpoint outputs/combo_100k/final.pt --output outputs/combo_100k_qbias
```

For another seed, copy the config and change `"seed"`. Numbers can differ slightly on another machine or
PyTorch version.

## 20k Champion Multi-Seed Breakdown (`configs/strategic_ddqn_softmax.json`)

Trained with Member 1 + Member 3 synergy (Double DQN + Softmax Exploration + Strategic Reward + CNN + One-Hot) across 3 independent seeds on GPU (matching `outputs/combo_20k_s42_eval`, `combo_20k_s7_eval`, `combo_20k_seed123_eval`):

| Seed | Evaluation Mode | Mean score | Score std | $\ge$512 reached | $\ge$1024 reached | Peak game score |
|---|---|---|---|---|---|---|
| **Seed 42** | Standard (`evaluate.py`) | **2,429.6** | 1,320.8 | 6.0% | 0.0% | 7,552 (Tile 512) |
| **Seed 7** | Standard (`evaluate.py`) | 2,339.6 | 1,304.7 | 5.0% | 0.0% | 7,500 (Tile 512) |
| **Seed 123** | Standard (`evaluate.py`) | 2,311.3 | 1,227.1 | **8.0%** | 0.0% | 7,084 (Tile 512) |
| **3-Seed Average** | **Standard (`evaluate.py`)** | **2,360.2** | — | **6.3%** | **0.0%** | **7,552** (Tile 512) |

---

## 100k Champion Multi-Seed Breakdown (`configs/strategic_ddqn_softmax.json`)

Trained with Member 1 + Member 3 synergy (Double DQN + Softmax Exploration + Strategic Reward + CNN + One-Hot) across 3 independent seeds on GPU (matching `outputs/combo_100k_s*_eval`):

| Seed | Evaluation Mode | Mean score | Score std | $\ge$512 reached | $\ge$1024 reached | Peak game score |
|---|---|---|---|---|---|---|
| **Seed 42** | Standard (`evaluate.py`) | 3,571.4 | 1,805.7 | 20.0% | 0.0% | 7,760 (Tile 512) |
| **Seed 7** | Standard (`evaluate.py`) | 3,629.6 | 1,853.5 | 17.0% | 1.0% | 10,524 (Tile 1024) |
| **Seed 123** | Standard (`evaluate.py`) | **6,136.1** | 2,277.2 | **65.0%** | **3.0%** | **14,524** (Tile 1024) |
| **3-Seed Average** | **Standard (`evaluate.py`)** | **4,445.7** | — | **34.0%** | **1.3%** | **14,524** (Tile 1024) |

---

## Scaling Beyond 100k: 300k Wider CNN (`evaluate.py`, No Search)

Testing whether removing classroom capacity bottlenecks (`channels=64`, `conv_depth=64`, `hidden_units=256`, `replay_capacity=50000`, `batch_size=128`, `epsilon_decay_steps=100000`, `total_steps=300000`, seed 123) scales pure reflex play under unmodified `evaluate.py` (`--episodes 100 --seed 2026`, matching `outputs/combo_300k_wide_s123_eval`):

| Training Scale (Seed 123) | Evaluation Mode | Mean score | Score std | $\ge$512 reached | $\ge$1024 reached | Peak game score |
|---|---|---|---|---|---|---|
| 20k (`ch=32, replay=20k`) | Standard (`evaluate.py`) | 2,311.3 | 1,227.1 | 8.0% | 0.0% | 7,084 (Tile 512) |
| 100k (`ch=32, replay=20k`) | Standard (`evaluate.py`) | 6,136.1 | 2,277.2 | 65.0% | 3.0% | 14,524 (Tile 1024) |
| **300k Wide (`ch=64, hidden=256, replay=50k`)** | **Standard (`evaluate.py`)** | **7,392.0** | 3,412.5 | **69.0%** | **28.0%** | **15,084** (Tile 1024) |

> **Key Finding:** Scaling network width, replay capacity, and training steps to 300k raises pure reflex `evaluate.py` to **7,392.0 mean score** and increases 1024 reach **9.3×** (from 3.0% to **28.0%**) with **zero search**.

### Wider CNN Checkpoint Learning Curve (300 Fresh Games, `--seed 4000`, `evaluate.py` Only)
*Evaluating saved checkpoints (`step_200000.pt`, `step_250000.pt`, `final.pt`) from `outputs/combo_300k_wide_s123/` on the exact same 300 unseen games (`outputs/combo_300k_wide_s123_eval300_*`, zero search):*

| Checkpoint | Evaluation Batch | Mean score | Score std | $\ge$512 reached | $\ge$1024 reached | $\ge$2048 reached | Peak game score |
|---|---|---|---|---|---|---|---|
| **`step_200000.pt` (200k)** 🏆 | 300 games (`--seed 4000`) | **7,684.2** | 3,780.5 | **77.7%** | 19.7% | **0.7% (2/300)** | **23,080** (**Tile 2048!**) |
| **`step_200000.pt` (200k)** | 500 games (`--seed 5000`) | **7,420.3** | 3,621.9 | 76.0% | **21.6%** | 0.0% (0/500) | 18,396 (Tile 1024) |
| **`step_200000.pt` (Pooled)** | **800 unseen games** | **7,519.3** | — | **76.6%** | **20.9% (167/800)** | **0.25% (2/800)** | **23,080** (**Tile 2048!**) |
| `step_250000.pt` (250k) | 300 games (`--seed 4000`) | 6,703.8 | 3,506.1 | 71.0% | 16.3% | 0.0% (0/300) | 19,084 (Tile 1024) |
| `final.pt` (300k) | 300 games (`--seed 4000`) | 6,734.6 | 3,240.1 | 69.7% | 18.0% | 0.0% (0/300) | 19,000 (Tile 1024) |

> 🏆 **Pure `evaluate.py` 2048 Milestone (Zero Search):** At **200k steps**, unmodified greedy `evaluate.py` officially reached the **2048 tile twice** across 800 unseen games (**0.25%** pooled rate, **20.9% $\ge$1024**, **7,519.3 mean**) — Episode 12 (`environment_seed=4011`, **22,556 points**, 1,166 moves) and Episode 275 (`environment_seed=4274`, **23,080 points**, 1,175 moves; backed by `outputs/combo_300k_wide_s123_eval300_200k/episodes.csv` and `outputs/combo_300k_wide_s123_eval500_200k/episodes.csv`). Performance peaked at 200k and plateaued/drifted slightly at 250k–300k under a fixed learning rate (`3e-4`), showing that checkpoint selection outperforms training blindly past convergence.

---

## Individual Member Results & Key Ablations

### Member 1: Kay Zin (Algorithm & Exploration)
- **Softmax Exploration (`configs/ddqn_softmax.json`):** Reached **3,364** mean score at 100k (peak seed: 4,300), dramatically outperforming linear $\epsilon$-greedy (1,671) and cosine $\epsilon$-decay (1,816) by dynamically scaling exploration based on action-value temperature.

### Member 2: Uihyeon Kim (Policy Gradient / Actor-Critic)
- Official student report benchmarks:
  - **A2C-n5 (Best Actor-Critic):** Mean Score **2,558** (Score std: 1,212, $\ge$512: 6.0%)
  - **A2C-ent0 (No entropy):** Mean Score **2,407** (Score std: 1,237, $\ge$512: 6.0%)
  - **REINFORCE baseline:** Mean Score **2,409** (Score std: 1,233, $\ge$512: 6.0%)
  - **A2C-n20 (Long rollout):** Mean Score **794** (Score std: 462, $\ge$512: 0.0%)

### Member 3: Sandi John (Reward Engineering & Representations)
- **Strategic V1 Reward (Score + Empty Bonus + Corner-Max):**
  - **20k steps solo:** **2,825.2** mean score (+65.7% over the 1,705 baseline, 12% $\ge$512).
- **Representation & Network Ablations (20k steps):**
  - **CNN + One-Hot + Strategic:** **2,825** (Solo DQN, 12% $\ge$512) / **3,007.5** (Double DQN, 20% $\ge$512)
  - **CNN + Log2 + Strategic (`outputs/eval_strategic_ddqn_log2_20k`):** **2,984.8** (12% $\ge$512)
  - **MLP + One-Hot + Strategic (`configs/strategic_ddqn_mlp.json`):** **2,198** (3-seed mean; peak single run: **2,890.4**, 17% $\ge$512)
  - **MLP + Log2 + Strategic (`configs/strategic_ddqn_mlp_log2.json`):** **2,093.8** (2.0% $\ge$512)
  - **MLP + Log2 + Raw Score (`configs/dqn_mlp.json`):** **2,281** (3-seed mean, 2.7% $\ge$512)
- **Strategic V2 Negative Ablation (100k steps):**
  - Score: **2,736** (Score std: 1,345, 7.0% $\ge$512).
  - *Analysis:* Adding strict monotonicity bonuses and a harsh $-25$ anti-dislodge penalty over-constrained the agent, making it play too conservatively compared to Strategic V1.

---

## Optional Extension: 1-Step Lookahead Search (`evaluate_lookahead.py`)

A post-training decision-time search method that simulates legal moves one step ahead using exact game transitions (`move_board`), prunes dead ends, and evaluates candidate successor states with the learned value network + empty-space safety buffer.

### Combo 1: Double DQN + Softmax + Strategic Reward (Kay Zin + Sandi) — 20k Steps (Same-Checkpoint Paired Comparison)
*Exact same GPU checkpoints evaluated on the same 100 games (`--seed 2026`): Greedy (`evaluate.py`) vs. 1-Step Lookahead (`evaluate_lookahead.py --empty-weight 8.0`):*

| Seed | Checkpoint | Greedy Mean (512 / 1024) | Lookahead Mean (512 / 1024 / 2048) | Peak Score | Relative Change |
|---|---|---|---|---|---|
| **Seed 42** | `combo_20k_s42/final.pt` | 2,429.6 (6.0% / 0.0%) | **6,159.0** (55.0% / 15.0% / 0.0%) | 14,008 (Tile 1024) | **+153.5%** |
| **Seed 7** | `combo_20k_s7/final.pt` | 2,339.6 (5.0% / 0.0%) | **6,621.1** (60.0% / 18.0% / 0.0%) | 14,572 (Tile 1024) | **+183.0%** |
| **Seed 123** | `combo_20k_seed123/final.pt` | 2,311.3 (8.0% / 0.0%) | **7,833.2** (**67.0%** / **34.0%** / **1.0%**) | **22,172** (**Tile 2048!**) | **+238.9%** |
| **3-Seed Mean** | — | **2,360.2** (6.3% / 0.0%) | **6,871.1** (**60.7%** / **22.3%** / **0.3%**) | **22,172** (**Tile 2048!**) | **+191.1%** |

> 🏆 **Verified 2048 Milestone:** Across all 3 independent 20k GPU checkpoints on the exact same 100 evaluation games, 1-step lookahead + empty-space buffer consistently nearly **triples** performance (**+191.1%** mean gain: 2,360.2 $\rightarrow$ **6,871.1**), lifting 1024 reach to **22.3%** and achieving a **verified 2048 tile** on Seed 123 (Episode 8, `environment_seed=2033`, **22,172 points**, 1,133 moves; backed by `outputs/combo_20k_seed123_lookahead/episodes.csv`)!

### Empty-Weight Sensitivity Sweep (200 Unseen Games, `--seed 3000`)
*Reusing the exact same `outputs/combo_20k_seed123/final.pt` checkpoint across 200 fresh evaluation games (`outputs/sweep_20k_s123_w*`) to isolate the effect of 1-step Q-lookahead (`w = 0`) vs. the empty-space safety buffer (`w = 4, 8, 12`):*

| `--empty-weight` | Mean score | Score std | $\ge$512 reached | $\ge$1024 reached | $\ge$2048 reached | Peak game score |
|---|---|---|---|---|---|---|
| **`w = 0`** *(Pure Q-lookahead, no heuristic)* | 7,934.9 | 3,696.5 | 69.5% | 29.5% | 0.0% | 18,496 (Tile 1024) |
| **`w = 4`** | 8,082.7 | 3,660.7 | **73.0%** | 30.0% | 0.0% | 19,592 (Tile 1024) |
| **`w = 8`** *(Sweet spot)* | **8,216.4** | 3,863.4 | 70.5% | **32.0%** | **0.5%** | **22,544** (**Tile 2048!**) |
| **`w = 12`** | 7,942.9 | 3,801.0 | 69.0% | 29.5% | 0.0% | 19,656 (Tile 1024) |

> **Key Finding:** Even with **`--empty-weight 0` (zero hand-crafted empty-cell bonus)**, pure 1-step Q-lookahead + dead-end pruning achieves **7,934.9 mean score** and **29.5% $\ge$1024** — proving ~95% of the lookahead gain comes from the learned Q-network itself. **`w = 8.0`** forms a clean inverted-U sweet spot (**8,216.4 mean**, **32.0% $\ge$1024**, and a second verified **2048 tile** at **22,544 points** on fresh unseen games).

---

### Combo 1: Double DQN + Softmax + Strategic Reward (Kay Zin + Sandi) — 100k Steps (Same-Checkpoint Paired Comparison)
*Exact same GPU checkpoints evaluated on the same 100 games (`--seed 2026`): Greedy (`evaluate.py`) vs. 1-Step Lookahead (`evaluate_lookahead.py --empty-weight 8.0`):*

| Seed | Checkpoint | Greedy Mean (512 / 1024) | Lookahead Mean (512 / 1024) | Greedy / Lookahead Peak | Relative Change |
|---|---|---|---|---|---|
| **Seed 42** | `combo_100k_s42/final.pt` | **3,571.4** (20.0% / 0.0%) | 3,246.1 (17.0% / **1.0%**) | 7,760 / 12,016 (Tile 1024) | −9.1% *(hurts)* |
| **Seed 7** | `combo_100k_s7/final.pt` | 3,629.6 (17.0% / 1.0%) | **5,595.7** (**47.0%** / **10.0%**) | 10,524 / 12,732 (Tile 1024) | **+54.2%** *(helps)* |
| **Seed 123** | `combo_100k_s123/final.pt` | **6,136.1** (**65.0%** / 3.0%) | 3,865.5 (22.0% / 3.0%) | **14,524** / 11,064 (Tile 1024) | **−37.0%** *(hurts)* |
| **3-Seed Mean** | — | **4,445.7** (**34.0%** / 1.3%) | 4,235.8 (28.7% / **4.7%**) | **14,524** (Tile 1024) | **−4.7%** |

> **Key Finding (Why Lookahead Helps 20k Universally but Becomes Seed-Dependent at 100k):** On undertrained 20k checkpoints (~2,360 mean), Q-values are still modest and noisy, so `8.0 × empty_cells` + dead-end pruning dominates and boosts every seed by +154% to +239%. At 100k steps, lookahead still helps weaker/mid checkpoints (**Seed 7: +54.2%**, lifting 1024 reach to **10.0%**) and raises average 1024 rate (**1.3% $\rightarrow$ 4.7%**), **but hurts the strongest converged Q-network (Seed 123: 6,136 $\rightarrow$ 3,866, −37.0%)** because a fixed empty-space heuristic overrides the deep CNN's superior learned macro-policy.

---

### Combo 2: A2C Actor-Critic + Strategic Reward (Uihyeon Kim + Sandi John)
*Comparison of standard policy evaluation vs. 1-step lookahead on A2C (100k steps, matching `outputs/student_strategic_100k_*`):*

| Model Checkpoint | Policy | Mean score | Score std | $\ge$512 reached | $\ge$1024 reached | Relative improvement |
|---|---|---|---|---|---|---|
| `student_strategic_100k/final.pt` | Standard reflex (`evaluate.py`) | 2,636.0 | 1,255.3 | 6.0% | 0.0% | Baseline |
| `student_strategic_100k/final.pt` | 1-step lookahead (`--empty-weight 8.0`) | 2,974.3 | 1,428.7 | 14.0% | 0.0% | +12.8% Score Boost |
| `student_strategic_100k/final.pt` | **1-step lookahead (`--empty-weight 20.0`)** | **3,066.6** | 1,613.1 | **16.0%** | **1.0%** | **+16.3% Score Boost** |

> **Key Finding:** Even though A2C fundamentally struggles on 2048 compared to DQN, 1-step lookahead with `--empty-weight 20.0` produced a **+16.3% performance boost** (+430.6 points), increased the 512 tile rate by **2.7×** (from 6.0% to 16.0%), and achieved A2C's **first 1024 tile (1.0%, peak game score 10,836)** on the exact same checkpoint!

---

## Reproduce evaluation

```bash
# Member 1 + 3 combo evaluation (Standard greedy reflex)
python evaluate.py --checkpoint outputs/combo_100k_seed123/final.pt --episodes 100 --output outputs/eval_combo_100k_seed123

# Member 1 + 3 combo evaluation (1-step lookahead)
python evaluate_lookahead.py --checkpoint outputs/combo_100k_seed7/final.pt --episodes 100 --output outputs/combo_100k_lookahead_100ep

# Member 2 + 3 combo evaluation (1-step lookahead)
python evaluate_lookahead.py --checkpoint outputs/student_strategic_100k/final.pt --episodes 100 --output outputs/student_strategic_100k_lookahead
```


---

## Supplemental Results: Member_1 and Member_2 Uploaded Experiment Archives

These tables summarize the actual evaluation files supplied in `results_kayzin.zip` and `results_uihyeon.zip`.

### Evaluation protocol

- Training budgets: 20,000 and 100,000 environment steps.
- Training seeds: 42, 7, and 123.
- Evaluation: 100 games per trained model.
- Evaluation environment seed: 2026.
- Learned agents use greedy action selection.
- The supplied summaries report 100 completed games and zero truncated games.
- Each three-seed mean below is the arithmetic mean of the three individual `summary.json` mean scores. It is not a pooled 300-game evaluation.

### Member_1 — DQN experiments

| Model | 20k mean | 100k mean |
|---|---:|---:|
| Starter DQN | 1,728.45 | 1,954.33 |
| Double DQN — Linear | 1,650.41 | 1,785.61 |
| Double DQN — Cosine | 1,638.67 | 1,761.72 |
| Double DQN — Softmax | 1,579.09 | 2,280.52 |
| Double DQN + Softmax + Strategic Reward | — | 3,891.36* |

### Member_2 — Actor-Critic experiments

| Model | 20k mean | 100k mean |
|---|---:|---:|
| REINFORCE | 1,827.47 | 1,384.12 |
| A2C (N=20) | 1,993.67 | 1,291.53 |
| A2C (N=5) | 2,010.25 | 2,485.71 |
| A2C (entropy=0) | 2,340.72 | 1,880.59 |
| Strategic A2C | 1,402.08* | 2,494.05* |

*Strategic reward experiments include Member_3's contribution. These are collaborative configurations and must not be attributed to Member_1 or Member_2 alone.*

### Member_1 — Baselines and Q-value diagnostics

| Measurement | Mean |
|---|---:|
| Random baseline | 1,040.72 |
| Greedy immediate-merge baseline | 2,073.24 |
| Starter DQN predicted Q | 297.45 |
| Starter DQN measured return | 658.59 |
| Starter DQN relative difference | -54.61% |
| Double DQN predicted Q | 289.65 |
| Double DQN measured return | 623.92 |
| Double DQN relative difference | -53.46% |

Q-value figures are unweighted averages of the three per-seed `q_bias_summary.json` records.

### Source and interpretation

- Member_1 source: `results/member_1/`
- Member_2 source: `results/member_2/`
- Detailed per-seed values: `docs/MEMBER1_MEMBER2_RESULT_AUDIT.md`
- Evaluation source mapping: `docs/PPT_NUMBER_SOURCES_MEMBER1_MEMBER2.csv`
- Q-value source mapping: `docs/Q_VALUE_SOURCES_MEMBER1.csv`

These are supplemental archived runs. Earlier result tables in this document are preserved as a separate result set and must not be silently replaced or mixed with these results.

The presentation must identify which result set it uses and use that same set consistently across its tables, figures, and speaker notes.
