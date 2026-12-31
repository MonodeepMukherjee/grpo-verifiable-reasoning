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
