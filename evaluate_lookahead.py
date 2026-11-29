"""1-step lookahead evaluation: combines exact game physics with Q-network value estimation."""
import argparse
from datetime import datetime
from pathlib import Path
import time
import numpy as np
import torch
from agents.registry import load_agent
from env import Game2048, move_board, legal_action_mask
from reporting import prepare_output, write_csv, write_json, summarize, plot_evaluation


def evaluate_lookahead_agent(agent, episodes=100, seed=2026, max_steps=20000, progress=True,
                             render=False, delay=0.0, empty_weight=8.0):
    if episodes < 1:
        raise ValueError("episodes must be >= 1")
    if delay < 0:
        raise ValueError("delay must be nonnegative")
    env = Game2048(max_steps=max_steps)
    records = []
    gamma = agent.config.gamma

    agent.model.eval()
    with torch.no_grad():
        for episode in range(1, episodes + 1):
            state, info = env.reset(seed=seed + episode - 1)
            if render:
                print(env.render(), flush=True)
            while True:
                mask = info["action_mask"]
                best_action = None
                best_val = -float("inf")

                for a in range(4):
                    if not mask[a]:
                        continue
                    next_b, score_gain, _ = move_board(state, a)
                    next_mask = legal_action_mask(next_b)
                    empty_count = float(np.count_nonzero(next_b == 0))
                    if not next_mask.any():
                        val = -1e9
                    elif hasattr(agent, "critic"):
                        # Member 2's A2C: Critic directly predicts state value V(next_state)
                        val = score_gain + gamma * agent.critic(agent.encode_batch([next_b]))[0, 0].item() + empty_weight * empty_count
                    else:
                        # DQN: Q-network predicts Q(next_state, action)
                        q = agent.model(agent.encode_batch([next_b]))[0]
                        legal = torch.as_tensor(next_mask, device=agent.device)
                        best_next = q.masked_fill(~legal, -torch.inf).max().item()
                        val = score_gain + gamma * best_next + empty_weight * empty_count

                    if val > best_val:
                        best_val = val
                        best_action = a

                if best_action is None:
                    raise ValueError(f"In episode {episode}, no legal action found")

                state, _, terminated, truncated, info = env.step(best_action)
                if render:
                    print(env.render(), flush=True)
                    if delay:
                        time.sleep(delay)
                if terminated or truncated:
                    break

            records.append({
                "episode": episode,
                "environment_seed": seed + episode - 1,
                "score": info["score"],
                "max_tile": info["max_tile"],
                "steps": info["steps"],
                "terminated": terminated,
                "truncated": truncated
            })
            if progress and (episode % 10 == 0 or episode == episodes):
                print(f"Lookahead Eval {episode}/{episodes} | score {info['score']} | max tile {info['max_tile']}", flush=True)

    return records


def main():
    parser = argparse.ArgumentParser(description="Evaluate agent with 1-step lookahead search")
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint (.pt)")
    parser.add_argument("--episodes", type=int, default=100, help="Number of evaluation episodes (default: 100)")
    parser.add_argument("--seed", type=int, default=2026, help="Starting environment seed (default: 2026)")
    parser.add_argument("--max-steps", type=int, default=20000, help="Per-episode step limit")
    parser.add_argument("--output", help="Evaluation output directory")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--render", action="store_true", help="Render each board")
    parser.add_argument("--delay", type=float, default=0.0)
    parser.add_argument("--empty-weight", type=float, default=8.0, help="Weight bonus for empty cells in lookahead (default: 8.0)")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    agent = load_agent(args.checkpoint, args.device)
    model_name = f"{agent.config.algorithm}_{agent.config.network}_lookahead"

    output = prepare_output(args.output or f"outputs/eval_{model_name}_{datetime.now():%Y%m%d_%H%M%S_%f}")
    records = evaluate_lookahead_agent(agent, args.episodes, args.seed, args.max_steps, render=args.render, delay=args.delay, empty_weight=args.empty_weight)
    summary = summarize(records, model_name)

    write_csv(output / "episodes.csv", records)
    write_csv(output / "summary.csv", [summary])
    write_json(output / "summary.json", summary)
    write_json(output / "evaluation_config.json", {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "episodes": args.episodes,
        "environment_seed_start": args.seed,
        "max_steps": args.max_steps,
        "device": args.device,
        "policy": "1-step lookahead + Q-value evaluation",
        "training_config": agent.config.to_dict()
    })
    plot_evaluation(records, summary, output)

    print(f"\nModel: {model_name}; completed {summary['episodes_completed']}/{args.episodes}")
    print(f"Mean score: {summary['mean_score']}; sample std: {summary['score_std']}")
    for tile in (512, 1024, 2048):
        rate = summary[f"rate_{tile}"]
        print(f">={tile}: {rate:.1%}" if rate is not None else f">={tile}: unavailable")
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
