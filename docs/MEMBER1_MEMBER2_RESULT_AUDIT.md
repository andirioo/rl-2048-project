# Member_1 and Member_2 — Verified Result Audit

This package contains the original result artifacts extracted from the uploaded `results_kayzin.zip` and `results_uihyeon.zip`.
No results were fabricated, rerun, or modified. Original JSON, CSV, PNG, and log files are preserved under `results/member_1/` and `results/member_2/`.

## Evaluation conditions confirmed from `evaluation_config.json`

- 100 requested evaluation episodes per trained checkpoint.
- Evaluation environment seed starts at 2026.
- Greedy policy for learned agents.
- Completed, naturally terminated episodes are used for summary metrics.
- All evaluation summary files checked in these two ZIPs report 100 completed episodes and zero truncated episodes.

## Member_1 — three-seed means

| Model | Training steps | Seed scores (7 / 42 / 123) | Mean |
|---|---:|---:|---:|
| Starter DQN | 20,000 | 7:1574.88 / 42:1614.00 / 123:1996.48 | 1,728.45 |
| Double DQN / linear | 20,000 | 7:1601.32 / 42:1679.84 / 123:1670.08 | 1,650.41 |
| Double DQN / cosine | 20,000 | 7:1476.64 / 42:1811.60 / 123:1627.76 | 1,638.67 |
| Double DQN / softmax | 20,000 | 7:1520.92 / 42:1479.24 / 123:1737.12 | 1,579.09 |
| Starter DQN | 100,000 | 7:2130.00 / 42:2051.88 / 123:1681.12 | 1,954.33 |
| Double DQN / linear | 100,000 | 7:1958.32 / 42:1614.96 / 123:1783.56 | 1,785.61 |
| Double DQN / cosine | 100,000 | 7:1880.88 / 42:1570.40 / 123:1833.88 | 1,761.72 |
| Double DQN / softmax | 100,000 | 7:1773.64 / 42:2063.24 / 123:3004.68 | 2,280.52 |
| Strategic DDQN + softmax | 100,000 | 7:3927.12 / 42:3492.24 / 123:4254.72 | 3,891.36 |

### Member_1 baselines and Q-value diagnostic

- Random baseline: 1,040.72 mean score (100 games).
- Greedy immediate-merge baseline: 2,073.24 mean score (100 games).
- Starter DQN Q diagnostic: mean predicted Q 297.45; mean actual return 658.59; relative difference −54.61%.
- Double DQN Q diagnostic: mean predicted Q 289.65; mean actual return 623.92; relative difference −53.46%.
- Q diagnostics are the unweighted means of the three per-seed `q_bias_summary.json` records for each model.

## Member_2 — three-seed means

| Model | Training steps | Seed scores (7 / 42 / 123) | Mean |
|---|---:|---:|---:|
| REINFORCE | 20,000 | 7:785.76 / 42:2409.00 / 123:2287.64 | 1,827.47 |
| A2C (N=20) | 20,000 | 7:2207.40 / 42:793.96 / 123:2979.64 | 1,993.67 |
| A2C (N=5) | 20,000 | 7:914.12 / 42:2558.32 / 123:2558.32 | 2,010.25 |
| A2C (entropy=0) | 20,000 | 7:2406.80 / 42:2406.80 / 123:2208.56 | 2,340.72 |
| Strategic A2C | 20,000 | 7:2070.12 / 42:1344.24 / 123:791.88 | 1,402.08 |
| REINFORCE | 100,000 | 7:870.68 / 42:870.68 / 123:2411.00 | 1,384.12 |
| A2C (N=20) | 100,000 | 7:2218.52 / 42:828.44 / 123:827.64 | 1,291.53 |
| A2C (N=5) | 100,000 | 7:2212.08 / 42:2686.72 / 123:2558.32 | 2,485.71 |
| A2C (entropy=0) | 100,000 | 7:2413.80 / 42:2406.80 / 123:821.16 | 1,880.59 |
| Strategic A2C | 100,000 | 7:2476.76 / 42:2413.80 / 123:2591.60 | 2,494.05 |

## PPT/script discrepancies that must not be hidden

The currently pasted 11-slide speaker script contains several values that are not supported by these two uploaded ZIPs. If these ZIPs are the source of truth, revise the corresponding Member_1/Member_2 PPT figures and speaker notes before claiming the PPT and repository match.

- Member_1 100k Starter DQN: ZIP mean is 1,954.33, not 1,832.
- Member_1 100k DDQN + cosine: ZIP mean is 1,761.72, not 1,816.
- Member_1 100k DDQN + softmax: ZIP mean is 2,280.52, not 3,364.
- Member_1 100k Strategic DDQN + softmax: ZIP mean is 3,891.36. The 4,446 figure is not supported by this ZIP.
- Member_2 100k REINFORCE: ZIP mean is 1,384.12 (supports a rounded 1,384).
- Member_2 100k standard A2C (N=20): ZIP mean is 1,291.53, not 2,411.
- Member_2 100k A2C (N=5): three-seed mean is 2,485.71. The 2,558.32 value is Seed 123 only.
- Therefore, standard A2C (N=20) did not outperform REINFORCE in these 100k ZIP results; N=5 A2C did score higher.

## Model checkpoints

Neither uploaded result ZIP contains `.pt` checkpoint files. After extraction, 27 existing `final.pt` files from the Mac-local `results_kayzin/` directory were copied into `results/member_1/`. Therefore, the repository contains 27 Member_1 checkpoints. No Member_2 checkpoint was supplied, so none is included.

## Scope

This package covers Member_1 and Member_2 only. Member_3 and team-combined experiments are intentionally excluded.

## Files

- `results/member_1/`: original artifacts from `results_kayzin.zip`, plus 27 existing local `final.pt` checkpoints.
- `results/member_2/`: all original artifacts from `results_uihyeon.zip`.
- `PPT_NUMBER_SOURCES_MEMBER1_MEMBER2.csv`: one row per per-seed evaluation summary, with exact JSON and CSV paths.
