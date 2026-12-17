# Comparing RLHF, DPO and GRPO

Compare RLHF, DPO and GRPO on one task with a verifiable answer. Each NumPy implementation exposes the feedback it needs, how it updates the policy and the cost of training.

The task: given a target $`t\in\{5,\ldots,15\}`$, emit four digits whose sum is $`t`$. It is trivially verifiable (code can score any completion), which is exactly the setting where the three algorithms' data requirements diverge most sharply.

## The three pipelines

| | RLHF (PPO) | DPO | GRPO |
|---|---|---|---|
| Live models | **4** — policy, frozen reference, reward model, critic | **2** — policy, frozen reference | **2** — policy, frozen reference (KL only) |
| Reward signal | learned reward model (pretrained on preference pairs) | implicit, from log-prob ratios vs. reference | programmatic verifier, scored online |
| Advantage baseline | learned critic (value head) | none needed (no RL loop) | group mean/std of sampled completions |
| Data needed upfront | preference pairs to pretrain the RM | full labeled preference dataset | none |
| Exploration | online rollouts | **none** (offline) — brittle off-distribution | online groups |
| Introduced by | InstructGPT-era ChatGPT training | [Rafailov et al., 2023](https://arxiv.org/abs/2305.18290) | [DeepSeek, 2024](https://arxiv.org/abs/2402.03300) |

![Comparing RLHF, DPO and GRPO · Architecture and data flow](docs/architecture.svg)

One way to hold all three at once: RLHF measures advantage with **external scores and an internal critic**; DPO **encodes preference implicitly** and skips both; GRPO **generates its own baseline from a group** and keeps the RL loop without the critic. All three produce aligned policies — they differ in how much machinery the alignment requires.

## Code map

| File | Responsibility |
|---|---|
| [`task.py`](task.py) | The environment: prompt sampling, step features (remaining budget + position), the ground-truth scorer, the bounded reward, exact-hit check. Shared by everything. |
| [`policy.py`](policy.py) | `SoftmaxPolicy` — a linear-softmax autoregressive policy with exact log-prob gradients. Every model in the lab (policies *and* frozen references) is an instance of this one class, so "how many models are live" is an honest count. |
| [`reward_model.py`](reward_model.py) | RLHF's extra ingredient: Bradley-Terry reward model fit on preference pairs, plus `build_preference_pairs` (simulated human labels — the winner is picked by the ground-truth scorer, the RM only ever sees who won). Also feeds DPO's dataset. |
| [`rlhf_ppo.py`](rlhf_ppo.py) | The 4-model pipeline: RM pretraining stage, rollouts, per-batch score normalization, critic baseline, clipped PPO surrogate, KL penalty to the reference. |
| [`dpo.py`](dpo.py) | The 2-model offline pipeline: cache the reference log-probabilities and minimize $`-\log\sigma(\beta\Delta)`$. Here $`\Delta`$ is the winner’s log policy-to-reference ratio minus the loser’s. Training uses fixed preference pairs. |
| [`grpo.py`](grpo.py) | The critic-free pipeline: G completions per prompt, code verifier scores, group-standardized advantages, KL to reference. |
| [`compare.py`](compare.py) | Entry point. Trains all three from the same zero-init policy, evaluates on identical held-out prompts, prints the results table and the machinery table, and asserts every method beats the untrained baseline. |

Data flow: `compare.py` → each trainer builds its own ingredients (`reward_model.py` for RLHF, preference pairs for DPO, nothing for GRPO) → all optimize the same `policy.py` class on `task.py`'s objective → one shared evaluation.

## Run it

```bash
pip install -r requirements.txt   # numpy only
python compare.py
```

Runs in well under a minute on a laptop, no GPU, no API keys. Output from a reference run (seeded, so numbers should be very close on any platform):

```
Untrained policy      : mean |sum-target| =  8.99   exact-hit =  2.0%
RLHF (PPO)            : mean |sum-target| =  0.90   exact-hit = 53.7%
DPO                   : mean |sum-target| =  4.27   exact-hit =  8.3%
GRPO                  : mean |sum-target| =  0.49   exact-hit = 87.7%
```

The ordering is the lesson: GRPO, optimizing a code verifier online, dominates on a verifiable task with the least machinery. RLHF lands close behind but had to pretrain a reward model and run four models to get there. DPO improves yet plateaus early — its offline pairs came from a random reference policy, and no exploration ever extends past what that data covered (the brittleness the offline setup trades for its simplicity). Assertions at the end of `compare.py` enforce that every method clearly beats the untrained baseline.

## What this is (and is not)

This is a pedagogical miniature: a linear policy, engineered features, a simulated labeler. It is faithful to the *structure* of each algorithm — the model counts, the data dependencies, the loss shapes, where the baseline comes from — not to the scale. Swap in a transformer policy and a real preference dataset and the same skeletons apply.

## References

- RLHF / InstructGPT: [Ouyang et al., 2022](https://arxiv.org/abs/2203.02155)
- DPO: [Rafailov et al., 2023 — Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
- GRPO: [Shao et al., 2024 — DeepSeekMath](https://arxiv.org/abs/2402.03300)
