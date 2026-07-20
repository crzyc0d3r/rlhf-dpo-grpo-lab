"""The RLHF-only ingredient: a reward model trained on preference pairs.

RLHF cannot start until this model exists -- that is one of its structural
costs. We simulate the human-labeling stage by sampling completion pairs,
letting task.true_score pick the winner (a stand-in for the human click),
and fitting a Bradley-Terry model:

    P(a beats b) = sigmoid(score(a) - score(b))

The score head is linear over simple sequence features (bias, signed error
d = sum - target, d^2, digit counts), trained by logistic regression. The
RM never sees the ground-truth score directly -- only who won.
"""

import numpy as np

from task import VOCAB, true_score

RM_DIM = 3 + VOCAB  # [1, d, d^2] + digit counts


def rm_features(seq, target: int) -> np.ndarray:
    d = float(sum(seq) - target)
    counts = np.bincount(np.asarray(seq), minlength=VOCAB).astype(float)
    return np.concatenate(([1.0, d, d * d], counts))


class RewardModel:
    def __init__(self):
        self.w = np.zeros(RM_DIM)

    def score(self, seq, target: int) -> float:
        return float(self.w @ rm_features(seq, target))

    def fit_preferences(self, pairs, lr: float = 0.05, epochs: int = 40):
        """pairs: list of (winner_seq, loser_seq, target)."""
        for _ in range(epochs):
            for win, lose, t in pairs:
                fw, fl = rm_features(win, t), rm_features(lose, t)
                z = self.w @ (fw - fl)
                p = 1.0 / (1.0 + np.exp(-z))
                self.w += lr * (1.0 - p) * (fw - fl)
        return self


def build_preference_pairs(policy, rng, n_pairs: int, prompts, candidates: int = 2) -> list:
    """Sample `candidates` completions per prompt, pair up the best and worst.

    The winner is picked by true_score -- the stand-in for a human labeler.
    The same routine feeds both the RLHF reward model (candidates=2, plain
    A/B comparisons) and the DPO dataset (candidates=4: labelers ranking a
    few samples and keeping the extremes is standard preference collection).
    """
    pairs = []
    for i in range(n_pairs):
        t = int(prompts[i % len(prompts)])
        samples = [policy.rollout(t, rng)[0] for _ in range(candidates)]
        scored = sorted(samples, key=lambda s: true_score(s, t))
        lose, win = scored[0], scored[-1]
        if true_score(win, t) == true_score(lose, t):
            continue  # ties teach nothing
        pairs.append((win, lose, t))
    return pairs
