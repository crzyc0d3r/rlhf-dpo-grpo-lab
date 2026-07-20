"""GRPO -- group-relative, critic-free (DeepSeek, 2024).

Keeps the RL framing but eliminates the critic: for every prompt the policy
samples a GROUP of completions, a programmatic verifier scores each, and the
advantage of each completion is computed from its own group's statistics:

    A_i = (r_i - mean(r_group)) / (std(r_group) + eps)

The group itself is the baseline. No reward model (the verifier is code),
no critic (group stats replace the value function), just the policy plus a
frozen reference for the KL anchor -- the RL loop intact at a fraction of
PPO's machinery.
"""

import numpy as np

from policy import SoftmaxPolicy
from task import reward01, sample_prompts

GROUP_SIZE = 8
KL_COEF = 0.02


def train_grpo(seed=0, steps=400, prompts_per_step=4, lr=0.3):
    rng = np.random.default_rng(seed)
    policy = SoftmaxPolicy()
    reference = policy.clone()  # KL anchor only

    for _ in range(steps):
        grad = np.zeros_like(policy.W)
        n_terms = 0
        for t in sample_prompts(rng, prompts_per_step):
            t = int(t)
            group = [policy.rollout(t, rng) for _ in range(GROUP_SIZE)]
            # The verifier: plain code, no learned model, no pretraining.
            rewards = np.array([reward01(seq, t) for seq, _, _ in group])
            adv = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
            for (seq, _, _), a in zip(group, adv):
                logp, g = policy.seq_logprob_and_grad(t, seq)
                logp_ref = reference.seq_logprob(t, seq)
                grad += float(a) * g - KL_COEF * (logp - logp_ref) * g
                n_terms += 1
        policy.W += lr * grad / max(n_terms, 1)

    return {
        "policy": policy,
        "live_models": 2,  # policy + frozen reference (no RM, no critic)
        "forward_pass_models": 2,
        "data_requirement": "none upfront -- online groups scored by a code verifier",
    }
