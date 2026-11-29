"""Student extension C: training rewards. Evaluation always uses the raw game score."""
import numpy as np


def compute_reward(state, next_state, info, config):
    # STUDENT EDIT C: Add rewards here; keep info['score'] and evaluation metrics unchanged.
    if config.reward == "score":
        value = float(info["score_delta"])
    elif config.reward == "merge_bonus":
        before, after = int(np.max(state)), int(np.max(next_state))
        bonus = 0.1 * np.log2(after) if after > before else 0.0
        value = float(info["merges"]) + bonus
    elif config.reward == "strategic":
        # 1. Base merge score
        score_gain = float(info["score_delta"])
        
        # 2. Empty cells bonus: encourage keeping breathing room on the board
        empty_count = float(np.count_nonzero(next_state == 0))
        empty_bonus = empty_count * 2.0
        
        # 3. Corner bonus: reward keeping the highest tile in one of the 4 corners
        max_tile = int(np.max(next_state))
        corners = [next_state[0, 0], next_state[0, 3], next_state[3, 0], next_state[3, 3]]
        if max_tile > 0:
            corner_scale = float(np.log2(max_tile))
            corner_bonus = (2.0 * corner_scale) if max_tile in corners else (-2.0 * corner_scale)
        else:
            corner_bonus = 0.0
            
        value = score_gain + empty_bonus + corner_bonus
    elif config.reward == "strategic_v2":
        # 1. Base merge score
        score_gain = float(info["score_delta"])
        
        # 2. Empty cells bonus: encourage keeping breathing room on the board
        empty_count = float(np.count_nonzero(next_state == 0))
        empty_bonus = empty_count * 2.0
        
        # 3. Corner lock bonus for the highest tile
        max_tile = int(np.max(next_state))
        corners_next = [next_state[0, 0], next_state[0, 3], next_state[3, 0], next_state[3, 3]]
        if max_tile > 0:
            corner_scale = float(np.log2(max_tile))
            corner_bonus = (3.0 * corner_scale) if max_tile in corners_next else (-3.0 * corner_scale)
        else:
            corner_bonus = 0.0
            
        # 4. Anti-dislodge penalty: heavily punish moving king tile out of corner
        max_prev = int(np.max(state))
        corners_prev = [state[0, 0], state[0, 3], state[3, 0], state[3, 3]]
        dislodge_penalty = 0.0
        if max_prev >= 128 and (max_prev in corners_prev) and (max_tile not in corners_next):
            dislodge_penalty = -25.0

        # 5. Monotonicity bonus: reward rows and columns that are sorted (snake pattern)
        mono_score = 0.0
        for i in range(4):
            r = next_state[i][next_state[i] > 0]
            if len(r) > 1:
                diffs = np.diff(r)
                if np.all(diffs <= 0) or np.all(diffs >= 0):
                    mono_score += 1.0
            c = next_state[:, i][next_state[:, i] > 0]
            if len(c) > 1:
                diffs_c = np.diff(c)
                if np.all(diffs_c <= 0) or np.all(diffs_c >= 0):
                    mono_score += 1.0

        value = score_gain + empty_bonus + corner_bonus + dislodge_penalty + (mono_score * 1.5)
    else:
        raise ValueError(f"Unknown reward: {config.reward}")
    return float(value * config.reward_scale)
