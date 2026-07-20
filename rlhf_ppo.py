"""RLHF with PPO -- the four-model pipeline.

Per training step this holds FOUR live models and touches all of them:

    1. policy      (being trained)          -- rollout + new log-probs
    2. reference   (frozen copy)            -- KL anchor
    3. reward model (pretrained on prefs)   -- scores every rollout
    4. critic      (linear value head)      -- baseline for advantages

Loop: sample prompts -> rollout policy -> reward model scores -> advantages
(vs. the critic baseline) -> clipped PPO update with a KL penalty keeping
the policy near the reference. The reward model must be trained on
preference pairs BEFORE any of this can begin.
"""

import numpy as np

from policy import SoftmaxPolicy
from reward_model import RewardModel, build_preference_pairs
from task import FEAT_DIM, sample_prompts

CLIP_EPS = 0.2
KL_COEF = 0.02
PPO_EPOCHS = 2


class Critic:
    """Linear state-value head: V(f) = v . f, fit to observed returns."""

    def __init__(self):
        self.v = np.zeros(FEAT_DIM)

    def value(self, f: np.ndarray) -> float:
        return float(self.v @ f)

    def update(self, feats, ret: float, lr: float = 0.05):
        for f in feats:
            err = ret - self.value(f)
            self.v += lr * err * f


def train_rlhf(seed=0, steps=400, batch=16, lr=0.25, rm_pairs=400):
    rng = np.random.default_rng(seed)
    policy = SoftmaxPolicy()
    reference = policy.clone()  # model 2: frozen reference

    # Stage 0 (mandatory prerequisite): train the reward model on
    # preference data. Four hundred "human" comparisons, Bradley-Terry fit.
    pref_prompts = sample_prompts(rng, 64)
    pairs = build_preference_pairs(reference, rng, rm_pairs, pref_prompts)
    rm = RewardModel().fit_preferences(pairs)  # model 3: reward model

    critic = Critic()  # model 4: critic
    forward_pass_models = 4  # policy, reference, reward model, critic

    for _ in range(steps):
        prompts = sample_prompts(rng, batch)
        rollouts = []
        for t in prompts:
            t = int(t)
            seq, feats, logp_old = policy.rollout(t, rng)  # fwd: policy
            r = rm.score(seq, t)  # fwd: reward model
            logp_ref = reference.seq_logprob(t, seq)  # fwd: reference
            rollouts.append((t, seq, feats, logp_old, logp_ref, r))

        # Standardize RM scores across the batch (RM scale is arbitrary).
        scores = np.array([r for *_, r in rollouts])
        std = scores.std() + 1e-8
        norm = (scores - scores.mean()) / std

        for _ in range(PPO_EPOCHS):
            grad = np.zeros_like(policy.W)
            for (t, seq, feats, logp_old, logp_ref, _), r_n in zip(rollouts, norm):
                # Advantage vs. critic baseline at the initial state. fwd: critic
                baseline = critic.value(feats[0])
                adv = float(r_n) - baseline
                logp_new, g = policy.seq_logprob_and_grad(t, seq)
                ratio = float(np.exp(logp_new - logp_old))
                # Clipped surrogate: zero gradient once the ratio is clipped
                # against the direction the advantage is pushing.
                unclipped = (adv >= 0 and ratio < 1 + CLIP_EPS) or (
                    adv < 0 and ratio > 1 - CLIP_EPS
                )
                if unclipped:
                    grad += ratio * adv * g
                # KL penalty keeps the policy near the frozen reference.
                grad -= KL_COEF * (logp_new - logp_ref) * g
            policy.W += lr * grad / len(rollouts)

        for (t, seq, feats, logp_old, logp_ref, _), r_n in zip(rollouts, norm):
            critic.update(feats, float(r_n))

    return {
        "policy": policy,
        "live_models": 4,
        "forward_pass_models": forward_pass_models,
        "data_requirement": f"{len(pairs)} preference pairs (reward-model pretraining) + online rollouts",
    }
