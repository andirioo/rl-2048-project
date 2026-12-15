# Member_1 / Member_2 — PPT Corrections Based on Uploaded Run Files

Use this note only for the Member_1 and Member_2 portions. It is derived from the uploaded `results_kayzin.zip` and `results_uihyeon.zip`, not from the older summary table in the repository.

## Member_1 — 100k results

| Metric | Current uploaded script | Verified 3-seed mean from ZIP | Action |
|---|---:|---:|---|
| Starter DQN | 1,832 | 1,954.33 | Replace |
| Double DQN + cosine | 1,816 | 1,761.72 | Replace |
| Double DQN + softmax | 3,364 | 2,280.52 | Replace |
| Strategic DDQN + softmax | 4,446 | 3,891.36 | This is a combined Member_1/Member_3 experiment; confirm ownership/source before changing the shared slide |
| Greedy baseline | 2,073 | 2,073.24 | Keep, rounded |

### Member_1 — Q-value diagnostic

Across three per-seed Q-bias summaries, the unweighted mean values are:

- Starter DQN: predicted Q = 297.45; realized return = 658.59; relative difference = −54.61%.
- Double DQN: predicted Q = 289.65; realized return = 623.92; relative difference = −53.46%.

Safe wording: “The starter DQN underestimated the measured return by about 55%, while Double DQN underestimated it by about 53% in these runs.”

### Suggested corrected speaker text — baseline and exploration

“Here’s why we wanted to improve the starter model. A simple rule that picks the move with the most immediate points scored 2,073 on average. The starter DQN scored 1,954 on average after 100,000 training steps across three seeds. So even after training, it was still slightly behind that simple rule.”

“With Double DQN, the cosine schedule scored 1,762 on average, while softmax scored 2,281. Softmax performed better than the linear Double DQN result of 1,786, so we used it in our combined model.”

## Member_2 — 100k results

| Metric | Current uploaded script | Verified result from ZIP | Action |
|---|---:|---:|---|
| REINFORCE | 1,384 | 1,384.12 (3-seed mean) | Keep, rounded |
| Standard A2C (N=20) | 2,411 | 1,291.53 (3-seed mean) | Replace |
| A2C (N=5) | 2,558 | 2,485.71 (3-seed mean) | Replace if describing the 3-seed result; 2,558.32 is Seed 123 only |

The 2,411.00 value in the uploaded Member_2 ZIP is the **single Seed 123 REINFORCE run**, not the 3-seed standard A2C mean.

### Suggested corrected speaker text — actor-critic comparison

“At 100,000 steps, REINFORCE averaged 1,384, while standard A2C with a 20-step rollout averaged 1,292 across three seeds. In a separate rollout-length experiment, the five-step A2C model averaged 2,486 across three seeds. One run, Seed 123, scored 2,558.”

### Suggested corrected conclusion

“Standard A2C did not outperform REINFORCE in this 100,000-step comparison. However, the five-step A2C variant achieved a higher three-seed mean of 2,486. This suggests that the rollout length had an important effect in our experiments.”

## 20k results for the Member_1 / Member_2 comparison table

| Model | Member_1 20k mean | Member_2 20k mean |
|---|---:|---:|
| Starter DQN | 1,728.45 | — |
| Double DQN | 1,650.41 | — |
| DDQN + cosine | 1,638.67 | — |
| DDQN + softmax | 1,579.09 | — |
| REINFORCE | — | 1,827.47 |
| A2C (N=20) | — | 1,993.67 |
| A2C (N=5) | — | 2,010.25 |
| A2C (entropy=0) | — | 2,340.72 |
| Strategic A2C | — | 1,402.08 |

## Important scope and interpretation

- Every per-seed evaluation summary in the two uploaded ZIPs reports 100 completed episodes and zero truncated episodes.
- Evaluation settings use 100 episodes, starting environment seed 2026, and greedy action selection for learned agents.
- The three-seed mean above is the arithmetic mean of the three per-seed `summary.json` mean scores. It is not a single 300-game pooled evaluation.
- Do not describe 2,558.32 as a three-seed mean; it is the Seed 123 A2C-N5 run.
- Do not say standard A2C beat REINFORCE for these uploaded 100k runs; the verified means are 1,291.53 vs. 1,384.12.
- The strategic DDQN result combines Member_1 and Member_3 contributions. The strategic A2C result combines Member_2 and Member_3 contributions. These shared results should not be presented as an individual member's work without clarifying the collaboration.
- The wider-CNN 200k checkpoint and the 20k combined lookahead experiment are outside this Member_1 / Member_2 package.

## Source locations

All per-seed scores are traceable to the `summary.json` and `episodes.csv` files under `results/member_1/` and `results/member_2/`. The source archive paths are recorded in `PPT_NUMBER_SOURCES_MEMBER1_MEMBER2.csv`.
