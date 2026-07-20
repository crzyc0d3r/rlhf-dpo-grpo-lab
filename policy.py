"""A linear-softmax autoregressive policy in plain NumPy.

One weight matrix W (VOCAB x FEAT_DIM). At each of the SEQ_LEN steps the
policy reads the step features (remaining budget + position), softmaxes
W @ f into a distribution over digits, and samples. Log-prob gradients are
exact and cheap:  d log p(a|f) / dW = (onehot(a) - probs) outer f.

Every algorithm in this lab -- the PPO policy, the frozen reference, and the
DPO/GRPO policies -- is an instance of this class, which keeps the
"how many models does this pipeline hold live?" comparison honest.
"""

import numpy as np

from task import FEAT_DIM, SEQ_LEN, VOCAB, step_features


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class SoftmaxPolicy:
    def __init__(self, W: np.ndarray | None = None):
        self.W = np.zeros((VOCAB, FEAT_DIM)) if W is None else W.copy()

    def clone(self) -> "SoftmaxPolicy":
        """A frozen snapshot (used as the reference model)."""
        return SoftmaxPolicy(self.W)

    def step_probs(self, f: np.ndarray) -> np.ndarray:
        return softmax(self.W @ f)

    def rollout(self, target: int, rng: np.random.Generator):
        """Sample one completion; return (seq, feats, logp_total)."""
        seq, feats, logp = [], [], 0.0
        s = 0
        for pos in range(SEQ_LEN):
            f = step_features(target, pos, s)
            p = self.step_probs(f)
            a = int(rng.choice(VOCAB, p=p))
            seq.append(a)
            feats.append(f)
            logp += float(np.log(p[a] + 1e-12))
            s += a
        return seq, feats, logp

    def seq_logprob(self, target: int, seq) -> float:
        """Recompute log p(seq | target) under the current weights."""
        logp, s = 0.0, 0
        for pos, a in enumerate(seq):
            f = step_features(target, pos, s)
            p = self.step_probs(f)
            logp += float(np.log(p[a] + 1e-12))
            s += a
        return logp

    def seq_logprob_and_grad(self, target: int, seq):
        """log p(seq) and its exact gradient wrt W (summed over steps)."""
        logp, s = 0.0, 0
        grad = np.zeros_like(self.W)
        for pos, a in enumerate(seq):
            f = step_features(target, pos, s)
            p = self.step_probs(f)
            logp += float(np.log(p[a] + 1e-12))
            dlogit = -p
            dlogit[a] += 1.0
            grad += np.outer(dlogit, f)
            s += a
        return logp, grad

    def greedy(self, target: int):
        seq, s = [], 0
        for pos in range(SEQ_LEN):
            f = step_features(target, pos, s)
            a = int(np.argmax(self.step_probs(f)))
            seq.append(a)
            s += a
        return seq
