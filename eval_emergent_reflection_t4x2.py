import json
import re
import time
import torch
import torch.multiprocessing as mp
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from grpo.rewards import extract_boxed_answer, normalize_number

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
TOTAL_EVAL = 200        # 100 questions per T4 GPU across 2 GPUs
BATCH_SIZE = 25         # Saturates T4 FP16 Tensor Cores without OOM
SYS = (
    "Solve the math problem step by step. Put your internal reasoning inside "
    "<think>...</think> tags, and place your final numerical answer inside \\boxed{}."
)

REFLECTION_PATTERNS = [
    r"\bwait\b",
    r"\bdouble[- ]check\b",
    r"\brecheck\b",
    r"\bverify\b",
    r"\bactually\b",
    r"\bmistake\b",
    r"\bhold on\b",
    r"\blet's check\b",
]

def has_reflection(text: str) -> bool:
    low = text.lower()
    return any(re.search(p, low) for p in REFLECTION_PATTERNS)

def worker(rank: int, world_size: int):
    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        device_map={"": rank},
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base, "./grpo-qwen-1.5b-lora")
    model.eval()
    model.config.use_cache = True

    ds = load_dataset("openai/gsm8k", "main", split="test").select(range(TOTAL_EVAL))
    ds = ds.shard(num_shards=world_size, index=rank)

    def run_pass(use_adapter: bool):
        recs = []
        for start in range(0, len(ds), BATCH_SIZE):
            batch = ds[start : start + BATCH_SIZE]
            prompts = [
                tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
                for q in batch["question"]
            ]
            inp = tok(prompts, return_tensors="pt", padding=True, padding_side="left").to(device)
            plen = inp["input_ids"].shape[1]

            with torch.no_grad():
                if use_adapter:
                    out = model.generate(**inp, max_new_tokens=320, do_sample=False, pad_token_id=tok.eos_token_id)
                else:
                    with model.disable_adapter():
                        out = model.generate(**inp, max_new_tokens=320, do_sample=False, pad_token_id=tok.eos_token_id)

            decoded = tok.batch_decode(out[:, plen:], skip_special_tokens=True)
            for q, ans, resp in zip(batch["question"], batch["answer"], decoded):
                truth = normalize_number(ans.split("####")[-1].strip())
                pred = normalize_number(extract_boxed_answer(resp))
                recs.append({
                    "question": q,
                    "truth": truth,
                    "pred": pred,
                    "correct": (pred == truth),
                    "reflected": has_reflection(resp),
                    "words": len(resp.split()),
                    "response": resp,
                })
        return recs

    t0 = time.time()
    base_recs = run_pass(use_adapter=False)
    grpo_recs = run_pass(use_adapter=True)
    print(f"[GPU {rank}] Completed {len(ds) * 2} batched generations in {time.time() - t0:.1f}s", flush=True)

    with open(f"audit_rank_{rank}.json", "w") as jf:
        json.dump({"base": base_recs, "grpo": grpo_recs}, jf)

if __name__ == "__main__":
    world_size = torch.cuda.device_count()
    print(f"Launching 2-GPU Parallel Batched Reasoning Audit across {world_size} T4s (N={TOTAL_EVAL})...", flush=True)
    mp.spawn(worker, args=(world_size,), nprocs=world_size, join=True)
