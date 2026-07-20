"""The toy alignment task: emit 4 digits whose sum hits a target.

A prompt is an integer target t in [5, 15]. A completion is a sequence of
SEQ_LEN digits (0-9). The ground-truth objective -- the thing a human labeler
or a verifier would care about -- is how close sum(digits) lands to t.

This gives all three algorithms the same playing field:
  * RLHF  : preference pairs derived from true_score train a reward model.
  * DPO   : the same preference pairs are consumed directly, no reward model.
  * GRPO  : true_score acts as a programmatic verifier at training time.
"""

import numpy as np

SEQ_LEN = 4
VOCAB = 10  # digits 0..9
PROMPT_MIN, PROMPT_MAX = 5, 15

# Step-feature layout: one-hot of the clipped "remaining budget" plus a
# one-hot of the position. A linear policy over these features is enough to
# learn "spend the remaining budget evenly across the remaining slots".
_REM_LO, _REM_HI = -5, 25
REM_DIM = _REM_HI - _REM_LO + 1  # 31
FEAT_DIM = REM_DIM + SEQ_LEN  # 35


def sample_prompts(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.integers(PROMPT_MIN, PROMPT_MAX + 1, size=n)


def step_features(target: int, pos: int, sum_so_far: int) -> np.ndarray:
    """Features the policy sees before emitting the digit at `pos`."""
    remaining = int(np.clip(target - sum_so_far, _REM_LO, _REM_HI))
    f = np.zeros(FEAT_DIM)
    f[remaining - _REM_LO] = 1.0
    f[REM_DIM + pos] = 1.0
    return f


def true_score(seq, target: int) -> float:
    """Ground truth quality: 0 is perfect, more negative is worse."""
    return -abs(int(sum(seq)) - int(target))


def reward01(seq, target: int) -> float:
    """true_score squashed to (0, 1] -- convenient as a bounded RL reward."""
    return float(np.exp(true_score(seq, target) / 2.0))


def exact_hit(seq, target: int) -> bool:
    return int(sum(seq)) == int(target)
