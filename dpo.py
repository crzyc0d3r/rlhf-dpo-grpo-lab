"""DPO -- the two-model, no-RL pipeline.

No reward model, no critic, no online exploration. The reward signal is
implicit: log-probability ratios between the current policy and a frozen
reference, computed on OFFLINE preference pairs (a winner and a loser
completion for the same prompt).

    z    = beta * [(log pi(w) - log ref(w)) - (log pi(l) - log ref(l))]
    loss = -log sigmoid(z)

Only two models are ever live (policy + frozen reference), but the entire
preference dataset must exist up front -- and if it doesn't cover a failure
mode, nothing at training time will discover it (no exploration).
"""

import numpy as np

from policy import SoftmaxPolicy
from reward_model import build_preference_pairs
from task import sample_prompts

BETA = 0.5


def train_dpo(seed=0, steps=400, batch=16, lr=0.4, n_pairs=1200):
    rng = np.random.default_rng(seed)
    policy = SoftmaxPolicy()
    reference = policy.clone()  # the only other live model

    # The offline dataset, gathered once before training. Same preference
    # format RLHF used to train its reward model -- consumed directly here
    # (labelers rank 4 samples per prompt; best vs. worst becomes the pair).
    prompts = sample_prompts(rng, 128)
    pairs = build_preference_pairs(reference, rng, n_pairs, prompts, candidates=4)
    # Reference log-probs never change; cache them once.
    ref_lp = [
        (reference.seq_logprob(t, w), reference.seq_logprob(t, l))
        for (w, l, t) in pairs
    ]

    for _ in range(steps):
        idx = rng.integers(0, len(pairs), size=batch)
        grad = np.zeros_like(policy.W)
        for i in idx:
            w_seq, l_seq, t = pairs[i]
            rlp_w, rlp_l = ref_lp[i]
            lp_w, g_w = policy.seq_logprob_and_grad(t, w_seq)
            lp_l, g_l = policy.seq_logprob_and_grad(t, l_seq)
            z = BETA * ((lp_w - rlp_w) - (lp_l - rlp_l))
            sig = 1.0 / (1.0 + np.exp(-z))
            grad += (1.0 - sig) * BETA * (g_w - g_l)
        policy.W += lr * grad / batch

    return {
        "policy": policy,
        "live_models": 2,
        "forward_pass_models": 2,  # policy + reference (cached)
        "data_requirement": f"{len(pairs)} labeled preference pairs upfront, no exploration",
    }
