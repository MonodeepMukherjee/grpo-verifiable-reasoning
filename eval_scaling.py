import json
from collections import Counter
import torch
import matplotlib.pyplot as plt
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from grpo.rewards import extract_boxed_answer, normalize_number

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
KS = [1, 2, 4, 8, 16]
NUM_EVAL = 30
SYS = (
    "Solve the math problem step by step. Put your internal reasoning inside "
    "<think>...</think> tags, and place your final numerical answer inside \\boxed{}."
)

tok = AutoTokenizer.from_pretrained(MODEL_ID)
base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map={"": 0})
model = PeftModel.from_pretrained(base, "./grpo-qwen-1.5b-lora")
ds = load_dataset("openai/gsm8k", "main", split="test").select(range(NUM_EVAL))

def score_scaling(label):
    model.eval()
    model.config.use_cache = True
    maj_hits = {k: 0 for k in KS}
    pass_hits = {k: 0 for k in KS}
    for idx, item in enumerate(ds):
        msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": item["question"]}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok([prompt] * max(KS), return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            out = model.generate(
                **inp,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
                pad_token_id=tok.eos_token_id,
            )
        preds = [
            normalize_number(extract_boxed_answer(tok.decode(seq[inp["input_ids"].shape[1]:], skip_special_tokens=True)))
            for seq in out
        ]
        truth = normalize_number(item["answer"].split("####")[-1].strip())
        for k in KS:
            sub = [p for p in preds[:k] if p is not None]
            voted = Counter(sub).most_common(1)[0][0] if sub else None
            if voted == truth:
                maj_hits[k] += 1
            if truth in sub:
                pass_hits[k] += 1
        if (idx + 1) % 5 == 0:
            print(f"[{label}] Progress: {idx + 1}/{NUM_EVAL}", flush=True)

    maj_acc = [round(maj_hits[k] / NUM_EVAL * 100, 1) for k in KS]
    pass_acc = [round(pass_hits[k] / NUM_EVAL * 100, 1) for k in KS]
    print(f"[{label}] Maj@k: {dict(zip(KS, maj_acc))} | Pass@k: {dict(zip(KS, pass_acc))}", flush=True)
    return maj_acc, pass_acc

with model.disable_adapter():
    base_maj, base_pass = score_scaling("Base Qwen2.5-1.5B")
grpo_maj, grpo_pass = score_scaling("GRPO Qwen2.5-1.5B")

with open("scaling_metrics.json", "w") as jf:
    json.dump({"ks": KS, "base_maj": base_maj, "grpo_maj": grpo_maj, "base_pass": base_pass, "grpo_pass": grpo_pass}, jf, indent=2)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(KS, base_maj, "o--", label="Base Model", color="#64748b", linewidth=2)
axes[0].plot(KS, grpo_maj, "o-", label="GRPO Post-Trained", color="#2563eb", linewidth=2.5)
axes[0].set_title("Majority Voting Accuracy (Maj@k)", fontweight="bold")
axes[0].set_xlabel("Samples per Question (k)")
axes[0].set_ylabel("Accuracy (%)")
axes[0].set_xticks(KS)
axes[0].grid(True, alpha=0.3)
axes[0].legend()

axes[1].plot(KS, base_pass, "s--", label="Base Model", color="#64748b", linewidth=2)
axes[1].plot(KS, grpo_pass, "s-", label="GRPO Post-Trained", color="#16a34a", linewidth=2.5)
axes[1].set_title("Upper-Bound Coverage (Pass@k)", fontweight="bold")
axes[1].set_xlabel("Samples per Question (k)")
axes[1].set_ylabel("Pass@k (%)")
axes[1].set_xticks(KS)
axes[1].grid(True, alpha=0.3)
axes[1].legend()

plt.tight_layout()
plt.savefig("test_time_scaling.png", dpi=200)
