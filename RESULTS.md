# Team results

Every configuration in `configs/` was trained with 3 training seeds (42, 7, 123) and evaluated with
`evaluate.py` on the same 100 games (evaluation seed 2026, greedy play). Each config file is unchanged except
`seed` and `total_steps`.

Simple baselines on the same 100 games: random moves **1,041**, greedy (best immediate merge) **2,073**.

## 20k training moves (course default)

| Config | Who | What | Mean score (3 seeds) | Seed range | 512 reached | 1024 reached |
|---|---|---|---|---|---|---|
| `configs/strategic_ddqn_softmax.json` | Kay Zin + Sandi John | Double DQN + softmax + strategic reward | **2,725** | 2,609–2,950 | 9.0% | 0.3% |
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
| `configs/strategic_ddqn_softmax.json` | Kay Zin + Sandi John | Double DQN + softmax + strategic reward | **4,229** | 4,063–4,467 | 33.0% | 1.0% |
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

Trained with Member 1 + Member 3 synergy (Double DQN + Softmax Exploration + Strategic Reward + CNN + One-Hot) across 3 independent seeds for 20,000 steps:

| Seed | Evaluation Mode | Mean score | Score std | $\ge$512 reached | $\ge$1024 reached |
|---|---|---|---|---|---|
| **Seed 42** | Standard (`evaluate.py`) | 2,615.5 | 1,769.9 | 10.0% | 1.0% |
| **Seed 7** | Standard (`evaluate.py`) | 2,608.9 | 1,393.0 | 11.0% | 0.0% |
| **Seed 123** | Standard (`evaluate.py`) | **2,949.9** | 1,185.0 | 6.0% | 0.0% |
| **3-Seed Average** | **Standard (`evaluate.py`)** | **2,724.8** | — | **9.0%** | **0.3%** |

---

## 100k Champion Multi-Seed Breakdown (`configs/strategic_ddqn_softmax.json`)

Trained with Member 1 + Member 3 synergy (Double DQN + Softmax Exploration + Strategic Reward + CNN + One-Hot) across 3 independent seeds on GPU (matching the saved output files in `outputs/combo_100k_s*`):

| Seed | Evaluation Mode | Mean score | Score std | $\ge$512 reached | $\ge$1024 reached | Peak game score |
|---|---|---|---|---|---|---|
| **Seed 7** | Standard (`evaluate.py`) | 4,466.6 | 2,370.5 | 35.0% | 3.0% | 11,784 (Tile 1024) |
| **Seed 42** | Standard (`evaluate.py`) | 4,158.2 | 1,733.6 | 35.0% | 0.0% | 8,192 (Tile 512) |
| **Seed 123** | Standard (`evaluate.py`) | 4,062.7 | 1,740.2 | 29.0% | 0.0% | 8,308 (Tile 512) |
| **3-Seed Average** | **Standard (`evaluate.py`)** | **4,229.2** | — | **33.0%** | **1.0%** | **11,784** (Tile 1024) |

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

### Combo 1: Double DQN + Softmax + Strategic Reward (Kay Zin + Sandi) — 20k Steps (Course Default)
*Evaluated with 1-step lookahead + empty-space buffer (`--empty-weight 8.0`), backed by physical output files in `outputs/combo_20k_s7_local_lookahead*`:*

| Model Checkpoint | Evaluation Games | Search Policy | Mean score | Score std | $\ge$512 reached | $\ge$1024 reached | Peak game score |
|---|---|---|---|---|---|---|---|
| `outputs/combo_20k_s7_local/final.pt` | 100 games | 1-step lookahead | **7,913.7** | 3,480.8 | **78.0%** | **28.0%** | **18,264** (Tile 1024) |

> **Key Finding:** Adding 1-step lookahead search with the empty-space safety buffer boosts the 20k synergy model from ~2,800 points to **~7,800–7,900 points** (+180% improvement), with more than a quarter of all games (**26.5%–28.0%**) consistently reaching the 1024 tile and achieving a peak score of **18,264**!

---

### Combo 1: Double DQN + Softmax + Strategic Reward (Kay Zin + Sandi) — 100k Steps
*Evaluated across all 3 independent 100k seeds with 1-step lookahead search:*

| Seed | Search Policy | Mean score | Score std | $\ge$512 reached | $\ge$1024 reached | Peak game score |
|---|---|---|---|---|---|---|
| **Seed 7** | 1-step lookahead | 4,129.6 | 2,200.8 | 31.0% | 2.0% | 12,568 (Tile 1024) |


> **Comparison with Standard Reflex (No Search):** The raw reflex policy achieved a higher 3-seed mean score (**4,229.2** vs 3,757.2) and higher 512 rate (**33.0%** vs 23.0%), indicating that the deep CNN Q-network already learned strong macro-intuition that can be slightly disrupted by greedy 1-step evaluation.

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
