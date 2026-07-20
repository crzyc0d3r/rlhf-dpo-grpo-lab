# rlhf-dpo-grpo-lab

RLHF, DPO, and GRPO are often lumped together as variations of one algorithm. They are not: they take different paths to the same destination (a policy aligned with a preference signal), and the differences show up in the training setup, the data you need, and what the pipeline costs to run. This lab implements all three **from scratch in plain NumPy** on one tiny verifiable task, so the machinery differences are visible in a couple hundred lines instead of buried in a training framework.

The task: given a target `t ∈ [5, 15]`, emit 4 digits whose sum hits `t`. It is trivially verifiable (code can score any completion), which is exactly the setting where the three algorithms' data requirements diverge most sharply.

## The three pipelines

| | RLHF (PPO) | DPO | GRPO |
|---|---|---|---|
| Live models | **4** — policy, frozen reference, reward model, critic | **2** — policy, frozen reference | **2** — policy, frozen reference (KL only) |
| Reward signal | learned reward model (pretrained on preference pairs) | implicit, from log-prob ratios vs. reference | programmatic verifier, scored online |
| Advantage baseline | learned critic (value head) | none needed (no RL loop) | group mean/std of sampled completions |
| Data needed upfront | preference pairs to pretrain the RM | full labeled preference dataset | none |
| Exploration | online rollouts | **none** (offline) — brittle off-distribution | online groups |
| Introduced by | InstructGPT-era ChatGPT training | [Rafailov et al., 2023](https://arxiv.org/abs/2305.18290) | [DeepSeek, 2024](https://arxiv.org/abs/2402.03300) |

```mermaid
flowchart LR
    subgraph RLHF["RLHF / PPO — 4 models live"]
        P1[policy] -->|rollout| RM[reward model<br/>pretrained on prefs]
        RM -->|score| ADV1[advantage]
        CR[critic] -->|baseline| ADV1
        REF1[frozen reference] -->|KL penalty| UP1[PPO clipped update]
        ADV1 --> UP1 --> P1
    end
    subgraph DPO["DPO — 2 models, offline"]
        DATA[(preference pairs<br/>winner / loser)] --> LOSS[log-prob ratio loss<br/>-log sigmoid]
        P2[policy] --> LOSS
        REF2[frozen reference] --> LOSS
        LOSS --> P2
    end
    subgraph GRPO["GRPO — group is the baseline"]
        P3[policy] -->|G samples/prompt| V[code verifier]
        V --> GS["A = (r - mean) / std"]
        REF3[frozen reference] -->|KL| UP3[policy-gradient update]
        GS --> UP3 --> P3
    end
```

One way to hold all three at once: RLHF measures advantage with **external scores and an internal critic**; DPO **encodes preference implicitly** and skips both; GRPO **generates its own baseline from a group** and keeps the RL loop without the critic. All three produce aligned policies — they differ in how much machinery the alignment requires.

## Code map

| File | Responsibility |
|---|---|
| `task.py` | The environment: prompt sampling, step features (remaining budget + position), the ground-truth scorer, the bounded reward, exact-hit check. Shared by everything. |
| `policy.py` | `SoftmaxPolicy` — a linear-softmax autoregressive policy with exact log-prob gradients. Every model in the lab (policies *and* frozen references) is an instance of this one class, so "how many models are live" is an honest count. |
| `reward_model.py` | RLHF's extra ingredient: Bradley-Terry reward model fit on preference pairs, plus `build_preference_pairs` (simulated human labels — the winner is picked by the ground-truth scorer, the RM only ever sees who won). Also feeds DPO's dataset. |
| `rlhf_ppo.py` | The 4-model pipeline: RM pretraining stage, rollouts, per-batch score normalization, critic baseline, clipped PPO surrogate, KL penalty to the reference. |
| `dpo.py` | The 2-model offline pipeline: cached reference log-probs, `-log σ(β·Δ log-ratio)` loss on winner/loser pairs, no exploration anywhere. |
| `grpo.py` | The critic-free pipeline: G completions per prompt, code verifier scores, group-standardized advantages, KL to reference. |
| `compare.py` | Entry point. Trains all three from the same zero-init policy, evaluates on identical held-out prompts, prints the results table and the machinery table, and asserts every method beats the untrained baseline. |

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
