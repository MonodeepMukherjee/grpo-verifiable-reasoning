import argparse
import json
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

from grpo.rollout import generate_rollouts
from grpo.rewards import compute_rewards
from grpo.grpo_loss import compute_grpo_loss, get_per_token_logps

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
GROUP_SIZE = 4
BATCH_SIZE = 2
GRPO_EPOCHS = 2

SYSTEM_PROMPT = (
    "Solve the math problem step by step. Put your internal reasoning inside "
    "<think>...</think> tags, and place your final numerical answer inside \\boxed{}."
)

def format_prompt(tokenizer, question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--out_metrics", type=str, default="training_metrics.json")
    parser.add_argument("--out_dir", type=str, default="./grpo-qwen-0.5b-lora")
    args = parser.parse_args()

    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        device_map="auto"
    )
    base_model.config.pad_token_id = tokenizer.pad_token_id
    base_model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM"
    )
    policy_model = get_peft_model(base_model, lora_config)
    optimizer = torch.optim.AdamW(policy_model.parameters(), lr=args.lr)

    dataset = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=42)
    history = []

    for step in range(args.steps):
        idx = (step * BATCH_SIZE) % (len(dataset) - BATCH_SIZE)
        batch = dataset[idx : idx + BATCH_SIZE]
        prompts = [format_prompt(tokenizer, q) for q in batch["question"]]
        truths = [ans.split("####")[-1].strip() for ans in batch["answer"] for _ in range(GROUP_SIZE)]

        seq_ids, prompt_len, completions = generate_rollouts(
            policy_model, tokenizer, prompts, group_size=GROUP_SIZE, max_new_tokens=256
        )
        rewards = compute_rewards(completions, truths)
        avg_len = sum(len(c.split()) for c in completions) / len(completions)

        rewards_tensor = torch.tensor(rewards, dtype=torch.float32, device=policy_model.device)
        grouped = rewards_tensor.view(-1, GROUP_SIZE)
        advantages = ((grouped - grouped.mean(dim=1, keepdim=True)) / (grouped.std(dim=1, keepdim=True) + 1e-8)).view(-1, 1)

        if advantages.abs().max().item() < 1e-6:
            print(f"[beta={args.beta}] Step {step + 1}/{args.steps} | Skipped (zero variance) | Reward: {rewards_tensor.mean().item():.2f}")
            continue

        policy_model.eval()
        with torch.no_grad():
            old_logps = get_per_token_logps(policy_model, seq_ids, prompt_len)
            with policy_model.disable_adapter():
                ref_logps = get_per_token_logps(policy_model, seq_ids, prompt_len)

        policy_model.train()
        for _ in range(GRPO_EPOCHS):
            optimizer.zero_grad()
            loss, mean_kl = compute_grpo_loss(
                policy_model, seq_ids, prompt_len, old_logps, ref_logps, advantages, beta=args.beta
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_model.parameters(), 1.0)
            optimizer.step()

        mean_reward = rewards_tensor.mean().item()
        history.append({"step": step + 1, "loss": loss.item(), "reward": mean_reward, "kl": mean_kl, "avg_words": avg_len})
        print(f"[beta={args.beta}] Step {step + 1}/{args.steps} | Loss: {loss.item():.4f} | Reward: {mean_reward:.2f} | KL: {mean_kl:.4f} | Words: {avg_len:.1f}")

        del seq_ids, old_logps, ref_logps, loss
        torch.cuda.empty_cache()

    policy_model.save_pretrained(args.out_dir)
    with open(args.out_metrics, "w") as jf:
        json.dump(history, jf, indent=2)
    print(f"Saved metrics to {args.out_metrics}")

if __name__ == "__main__":
    main()
