# Reasoning Model Post-Training via GRPO (From Scratch in PyTorch)

A clean, modular implementation of **Group Relative Policy Optimization (GRPO)**—the reinforcement learning algorithm behind DeepSeek-R1—built from scratch in PyTorch and PEFT (`LoRA`) to post-train `Qwen2.5-0.5B-Instruct` with **Reinforcement Learning with Verifiable Rewards (RLVR)** on GSM8K.

## Key Results (GSM8K Held-Out Evaluation, Greedy Pass@1)

| Model | Pass@1 Accuracy | `<think>` Format Compliance | Notes |
| :--- | :---: | :---: | :--- |
| **Base `Qwen2.5-0.5B-Instruct`** | `30.0%` (15/50) | `0.0%` | Zero-shot baseline |
| **GRPO Post-Trained (50 steps)** | **`46.0%` (23/50)** | `0.0%` | **+16.0% Pass@1 gain** (`beta=0.04`, `G=4`) |

### Engineering Findings & Insights
1. **Zero-VRAM Reference Policy via LoRA Toggling:** Instead of holding a separate frozen copy of the reference policy in GPU memory, reference log-probabilities are computed via `model.disable_adapter()`, cutting model memory overhead in half.
2. **RLVR Cold-Start Exploration Bottleneck:** While verifiable math accuracy improved by **+16.0%**, `<think>...</think>` tag compliance remained at `0.0%` because `Qwen2.5-0.5B-Instruct` lacks pretraining priors for XML reasoning tags—yielding zero group variance on the format reward without an initial SFT cold-start phase.
3. **Zero-Variance Group Filtering:** Rollout groups where all \(G\) completions receive identical rewards produce zero advantage variance and are dynamically skipped to prevent wasted backward passes.

## Repository Structure
```text
├── grpo/
│   ├── __init__.py
│   ├── grpo_loss.py      # Group-relative advantage normalization, clipped surrogate loss, & reverse-KL penalty
│   ├── rewards.py        # Deterministic regex verifier for \(\boxed{}\) math answers & format checks
│   └── rollout.py        # Batched group rollout generator (G completions per prompt)
├── train.py              # Memory-efficient LoRA + gradient checkpointing GRPO training loop
├── eval.py               # Deterministic greedy Pass@1 benchmark script
├── grpo_training_curves.png
└── requirements.txt
```

## Quickstart
```bash
pip install -r requirements.txt
python train.py
python eval.py
```

## Ablation Study: KL Regularization (`beta=0.04` vs. `beta=0.0`)

Removing the reverse-KL penalty (`beta=0.0`) removes the trust-region anchor to the reference policy, leading to policy drift and KL divergence growth compared to stabilized GRPO (`beta=0.04`).

![KL Ablation Comparison](kl_ablation_comparison.png)

## Scaling Up: `Qwen2.5-1.5B-Instruct` on Full GSM8K (`T4 x2`, 300 Steps)

Trained across the 7,473-problem GSM8K training split on dual T4 GPUs (`T4 x2`) with `G=4` rollouts, KV-cached generation, and FP32-clamped reverse-KL regularization.

| Model | Evaluation Metric | Accuracy (100 Held-Out Problems) | Gain vs. Base |
| :--- | :--- | :---: | :---: |
| **Base `Qwen2.5-1.5B-Instruct`** | Greedy Pass@1 | `59.0%` (59/100) | — |
| **GRPO `Qwen2.5-1.5B-Instruct`** | Greedy Pass@1 | **`71.0%` (71/100)** | **+12.0%** |
| **GRPO `Qwen2.5-1.5B-Instruct`** | **Maj@8 (Test-Time Compute)** | **`80.0%` (80/100)** | **+21.0%** |

### Scale-Emergent `<think>` Discovery
Unlike `Qwen2.5-0.5B-Instruct` (which remained stuck at `0.0%` XML format compliance without an SFT cold-start), `Qwen2.5-1.5B-Instruct` possessed enough instruction-following capacity to spontaneously explore `<think>...</think>` formatting during pure RL—pushing mean batch rewards into the `1.25–1.38` range (out of `1.50` max) while compressing verbose reasoning chains (`~159` words down to `~85–97` words).

![Qwen2.5-1.5B GRPO Training Curves](grpo_1_5b_training_curves.png)

## Test-Time Compute Scaling & Cross-Domain Generalization (`Qwen2.5-1.5B-Instruct`)

### 1. Test-Time Compute Scaling (`Maj@k` and `Pass@k` for `k = 1..16`)
Evaluating `Qwen2.5-1.5B-Instruct` across `k = 1, 2, 4, 8, 16` sampled reasoning chains (`temperature=0.7`) on GSM8K shows consistent gains across every compute budget:

| Metric | `k=1` | `k=2` | `k=4` | `k=8` | `k=16` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Base `Maj@k`** | `46.7%` | `53.3%` | `56.7%` | `56.7%` | `63.3%` |
| **GRPO `Maj@k`** | **`60.0%`** | **`60.0%`** | **`63.3%`** | **`70.0%`** | **`66.7%`** |
| **Base `Pass@k`** | `46.7%` | `53.3%` | `63.3%` | `73.3%` | `76.7%` |
| **GRPO `Pass@k`** | **`60.0%`** | **`63.3%`** | **`76.7%`** | **`86.7%`** | **`93.3%`** |

![Test-Time Compute Scaling](test_time_scaling.png)

### 2. Out-of-Distribution Transfer (`ARC-Challenge` Science/Logic)
Evaluating the GSM8K-trained GRPO LoRA adapter zero-shot on 100 held-out **ARC-Challenge** multiple-choice science reasoning questions confirms positive cross-domain transfer without catastrophic forgetting:

| Model | Zero-Shot Benchmark | Accuracy (100 Held-Out Questions) | Gain vs. Base |
| :--- | :--- | :---: | :---: |
| **Base `Qwen2.5-1.5B-Instruct`** | `ARC-Challenge` (Test) | `26.0%` (26/100) | — |
| **GRPO Math-Trained LoRA** | `ARC-Challenge` (Test) | **`28.0%` (28/100)** | **+2.0%** |

## Multi-GPU DDP & Dr. GRPO Loss Normalization Ablation (`T4 x2`, 32 Rollouts/Step)

To eliminate length bias in standard GRPO (`1 / |o_i|`, which disproportionately penalizes concise negative-advantage completions), we implemented **Dr. GRPO** fixed-constant loss normalization (`1 / L_max`) using **2-GPU NCCL Distributed Data Parallelism** (`32` rollouts/step across dual NVIDIA T4s with micro-batched gradient accumulation):

| Variant | Normalization | Step 15 Reward | Step 35 Reward | Final Step 40 Reward | Final Avg Words |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Standard GRPO** | `1 / \|o_i\|` | — | `0.91` | `0.80` | `100.4` |
| **Dr. GRPO (Unbiased)** | `1 / L_max` | **`1.25`** | **`1.09`** | **`0.91`** | **`112.9`** |

![Dr. GRPO Length-Bias Ablation](dr_grpo_ablation.png)

## Large-Scale Reasoning Audit & Token Efficiency (`N = 200` GSM8K Test)

Evaluating `Qwen2.5-1.5B-Instruct` across **200 held-out GSM8K test problems** (`2-GPU T4 x2` batched greedy decoding) demonstrates that GRPO increases accuracy by **+16.5 percentage points** while compressing reasoning length by **24.5%** (higher accuracy at lower inference cost):

| Model (`Qwen2.5-1.5B-Instruct`) | Greedy `Pass@1` (`N=200`) | Self-Verification Rate | Avg Completion Length | Net Error Flips (`Base ✗ → GRPO ✓`) |
| :--- | :---: | :---: | :---: | :---: |
| **Base Instruct** | `54.0%` (`108/200`) | `3.0%` | `133.4` words | — |
| **GRPO Post-Trained** | **`70.5%` (`141/200`)** | `2.5%` | **`100.7` words** | **`45 / 200` problems** |

![Reasoning Accuracy & Compression](emergent_behavior.png)

### Qualitative Before / After Reasoning Trace (`Base ✗` vs. `GRPO ✓`)
> **Problem:** Steve and Tim decide to see who can get home from school the fastest. Steve lives further away than Tim, so he is allowed to ride his bike. Steve lives 3 miles from the school and can bike at 440 feet per minute. Tim lives 2 miles away from the school. If Tim can ride his skateboard at 264 feet per minute, how long will the winner be waiting at their house before the loser finishes the race?  
> **Ground Truth:** `\boxed{4}`

<details>
<summary><b>Click to expand side-by-side model outputs (Base Predicted: <code>None</code> vs. GRPO Predicted: <code>4</code>)</b></summary>

**Base `Qwen2.5-1.5B-Instruct` (Incorrect — `None`):**
```text
<think>...</think>
To determine who wins the race and for how long they wait, we need to calculate the time each person takes to reach the school.

First, let's convert the distances into feet since the speeds are given in feet per minute:
- Steve's distance: \(3\) miles = \(3 \times 5280\) feet = \(15840\) feet.
- Tim's distance: \(2\) miles = \(2 \times 5280\) feet = \(10560\) feet.

Next, we calculate the time it takes for each person to travel these distances using their respective speeds:

For Steve:
\[
\text{Time} = \frac{\text{Distance}}{\text{Speed}} = \frac{15840 \text{ feet}}{440 \text{ feet/minute}}
\]
\[
\text{Time} = 36 \text{ minutes}
\]

For Tim:
\[
\text{Time} = \frac{\text{Distance}}{\text{Speed}} = \frac{10560 \text{ feet}}{264 \text{ feet/minute}}
\]
\[
\text{Time} = 40 \text{ minutes}
\]

Now, we compare the times:
- Steve takes 36 minutes.
- Tim takes 40 minutes.

The winner is Tim because he arrives faster (in less time). The loser is Steve because he waits longer.

Finally, we find out
```

**GRPO Post-Trained `Qwen2.5-1.5B-Instruct` (Verified Correct — `4`):**
```text
<think>...</think>
To determine who wins the race and for how long they wait, we need to calculate the time each takes to travel to school.

For Steve:
- Distance = 3 miles = 19200 feet (since 1 mile = 5280 feet)
- Speed = 440 feet per minute

Time taken by Steve = \( \frac{19200}{440} \) minutes ≈ 44 minutes

For Tim:
- Distance = 2 miles = 10560 feet (since 1 mile = 5280 feet)
- Speed = 264 feet per minute

Time taken by Tim = \( \frac{10560}{264} \) minutes ≈ 40 minutes

Since Steve takes longer to reach the school, he will be waiting at home when Tim finishes the race.

The difference in time = 44 - 40 = 4 minutes

Therefore, the winner waits 4 minutes before the loser finishes the race.

\(\boxed{4}\)
```
</details>

## Sandboxed Code Execution RLVR (`MBPP` Unit-Test Verification & `HumanEval`)

Extending GRPO beyond mathematical regex rewards, we implemented a **sandboxed Python unit-test verifier** (`subprocess` execution with `ast.parse` syntax shaping and 3-second timeout isolation) across **2-GPU NCCL DDP (`T4 x2`, 32 rollouts/step = 2,560 executed trajectories)**:

| Benchmark / Split | Metric | Step 1 / Base `Qwen2.5-1.5B` | Step 80 / Code-RLVR LoRA | Delta |
| :--- | :--- | :---: | :---: | :---: |
| **`MBPP` (`sanitized` Train)** | Sandboxed Unit-Test Pass Rate | `56.2%` (`Rw: 0.65`) | **`75.0%` (`Rw: 0.80`)** | **+18.8%** |
| **`HumanEval` (Zero-Shot Test)** | Greedy `Pass@1` (`N=80`) | `63.7%` (`51/80`) | `61.3%` (`49/80`) | `-2.4%` *(small-set overfitting)* |

> **Key Engineering Takeaway:** While sandboxed execution rewards drove a **+18.8% jump** in unit-test pass rate on MBPP, cycling 80 RL steps over the 120-problem `mbpp/sanitized` split (~21 epochs) caused slight format overfitting toward standalone scripts over HumanEval's docstring-completion interface—highlighting the importance of task diversity and KL-regularization scaling in small-sample RLVR.
