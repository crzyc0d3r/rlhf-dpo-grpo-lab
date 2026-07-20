"""Run RLHF (PPO), DPO, and GRPO on the same task and compare the machinery.

All three start from the same zero-initialized policy, train with a small,
comparable budget, and are evaluated on the same held-out prompts. The point
is not squeezing out the best score -- it is seeing, side by side, how much
infrastructure each algorithm needs to reach an aligned policy.
"""

import numpy as np

from dpo import train_dpo
from grpo import train_grpo
from policy import SoftmaxPolicy
from rlhf_ppo import train_rlhf
from task import exact_hit, sample_prompts, true_score

EVAL_SEED = 1234
EVAL_N = 300


def evaluate(policy: SoftmaxPolicy, seed=EVAL_SEED, n=EVAL_N):
    rng = np.random.default_rng(seed)
    prompts = sample_prompts(rng, n)
    errs, hits = [], 0
    for t in prompts:
        t = int(t)
        seq, _, _ = policy.rollout(t, rng)
        errs.append(-true_score(seq, t))
        hits += exact_hit(seq, t)
    return float(np.mean(errs)), hits / n


def main():
    baseline_err, baseline_hit = evaluate(SoftmaxPolicy())
    print(f"Untrained policy      : mean |sum-target| = {baseline_err:5.2f}   exact-hit = {baseline_hit:5.1%}")
    print("-" * 98)

    runs = [
        ("RLHF (PPO)", train_rlhf),
        ("DPO", train_dpo),
        ("GRPO", train_grpo),
    ]
    rows = []
    for name, fn in runs:
        out = fn(seed=0)
        err, hit = evaluate(out["policy"])
        rows.append((name, out, err, hit))
        print(f"{name:<22}: mean |sum-target| = {err:5.2f}   exact-hit = {hit:5.1%}")

    print("-" * 98)
    print(f"{'algorithm':<12} {'live models':<14} {'fwd-pass models/step':<22} data requirement")
    for name, out, _, _ in rows:
        print(
            f"{name:<12} {out['live_models']:<14} {out['forward_pass_models']:<22} {out['data_requirement']}"
        )
    print("-" * 98)
    print(
        "Reading the table: RLHF measures advantage with external scores (reward model)\n"
        "plus an internal critic; DPO encodes preference implicitly and skips both;\n"
        "GRPO generates its own baseline from a group and keeps the RL loop critic-free."
    )

    # Sanity gate for CI/scripted runs. Every method must clearly cut the
    # mean error; the exact-hit bar is method-aware because the ceilings
    # genuinely differ: GRPO optimizes the verifier online, RLHF optimizes a
    # learned proxy of it, and DPO is capped by whatever its offline pairs
    # happened to cover (the no-exploration brittleness, on display).
    bars = {"RLHF (PPO)": 0.10, "DPO": 0.05, "GRPO": 0.15}
    for name, _, err, hit in rows:
        assert err < baseline_err - 2.5, f"{name} barely moved mean error ({err:.2f})"
        assert hit > baseline_hit + bars[name], f"{name} failed to improve enough ({hit:.1%})"
    print("All three trainers improved on the untrained baseline. OK.")


if __name__ == "__main__":
    main()
