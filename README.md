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
