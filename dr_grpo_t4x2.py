import os
import json
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from grpo.rewards import compute_rewards

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
GROUP_SIZE = 8          # 8 rollouts/prompt (32 trajectories/step across 2 T4s)
BATCH_SIZE = 2          # 2 prompts per GPU (16 sequences/GPU)
MICRO_BATCH = 4         # Process 4 sequences at a time in backward() -> <8GB VRAM!
STEPS = 40
MAX_NEW_TOKENS = 256
SYS = (
    "Solve the math problem step by step. Put your internal reasoning inside "
    "<think>...</think> tags, and place your final numerical answer inside \\boxed{}."
)

def get_per_token_logps(model, input_ids, prompt_len):
    logits = model(input_ids).logits[:, :-1, :].float()
    targets = input_ids[:, 1:]
    lp = F.log_softmax(logits, dim=-1)
    return torch.gather(lp, -1, targets.unsqueeze(-1)).squeeze(-1)[:, prompt_len - 1:]

def run_worker(rank: int, world_size: int, normalize_by_length: bool, out_file: str):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29502"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    torch.manual_seed(99 + rank)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        attn_implementation="sdpa",
    ).to(device)
    base.config.pad_token_id = tok.pad_token_id
    base.gradient_checkpointing_enable()

    lora = LoraConfig(
        r=32,
        lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lora)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)

    ds = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=99)
    ds = ds.shard(num_shards=world_size, index=rank)

    hist = []
    t0 = time.time()

    for s in range(STEPS):
        idx = (s * BATCH_SIZE) % (len(ds) - BATCH_SIZE)
        b = ds[idx : idx + BATCH_SIZE]
        prompts = [
            tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
            for q in b["question"]
        ]
        truths = [a.split("####")[-1].strip() for a in b["answer"] for _ in range(GROUP_SIZE)]

        # 1. Parallel KV-cached rollout generation on each T4
        model.eval()
        model.config.use_cache = True
        expanded = [p for p in prompts for _ in range(GROUP_SIZE)]
        inp = tok(expanded, return_tensors="pt", padding=True, padding_side="left").to(device)
        plen = inp["input_ids"].shape[1]

        with torch.no_grad():
            seqs = model.generate(
                **inp,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                pad_token_id=tok.eos_token_id,
            )

        comps = tok.batch_decode(seqs[:, plen:], skip_special_tokens=True)
        rw = torch.tensor(compute_rewards(comps, truths), dtype=torch.float32, device=device)
        grp = rw.view(-1, GROUP_SIZE)
        adv = ((grp - grp.mean(1, keepdim=True)) / (grp.std(1, keepdim=True) + 1e-8)).view(-1, 1)
        words = sum(len(c.split()) for c in comps) / len(comps)

        # 2. Chunked Old & Reference log-probs (zero OOM)
        old_list, ref_list = [], []
        with torch.no_grad():
            for i in range(0, seqs.size(0), MICRO_BATCH):
                chunk = seqs[i : i + MICRO_BATCH]
                old_list.append(get_per_token_logps(model, chunk, plen))
                with model.disable_adapter():
                    ref_list.append(get_per_token_logps(model, chunk, plen))
        old = torch.cat(old_list, dim=0)
        ref = torch.cat(ref_list, dim=0)

        # 3. Micro-batched GRPO vs. Dr. GRPO Policy Update with NCCL AllReduce
        model.train()
        model.config.use_cache = False
        num_chunks = seqs.size(0) // MICRO_BATCH

        for _ in range(2):
            opt.zero_grad()
            for i in range(0, seqs.size(0), MICRO_BATCH):
                c_seqs = seqs[i : i + MICRO_BATCH]
                c_old = old[i : i + MICRO_BATCH]
                c_ref = ref[i : i + MICRO_BATCH]
                c_adv = adv[i : i + MICRO_BATCH]

                plp = get_per_token_logps(model, c_seqs, plen)
                mask = (c_seqs[:, plen:] != tok.eos_token_id).float()

                ratio = torch.exp(torch.clamp(plp - c_old, -10.0, 10.0))
                pg = -torch.min(ratio * c_adv, torch.clamp(ratio, 0.8, 1.2) * c_adv)
                lr = torch.clamp(c_ref - plp, -10.0, 10.0)
                kl = torch.exp(lr) - lr - 1.0
                per_tok = (pg + 0.04 * kl) * mask

                if normalize_by_length:
                    loss = (per_tok.sum(1) / (mask.sum(1) + 1e-8)).mean() / num_chunks
                else:
                    loss = (per_tok.sum(1) / MAX_NEW_TOKENS).mean() / num_chunks

                loss.backward()

            for param in model.parameters():
                if param.requires_grad and param.grad is not None:
                    dist.all_reduce(param.grad.data, op=dist.ReduceOp.AVG)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        stats = torch.tensor([rw.mean().item(), words], device=device)
        dist.all_reduce(stats, op=dist.ReduceOp.AVG)

        if rank == 0:
            mean_rw, mean_w = stats[0].item(), stats[1].item()
            hist.append({"step": s + 1, "reward": mean_rw, "words": mean_w})
            if (s + 1) % 5 == 0 or s == 0:
                tag = "Standard GRPO" if normalize_by_length else "Dr. GRPO"
                print(f"[{tag} | T4x2 DDP] Step {s+1}/{STEPS} ({time.time()-t0:.1f}s) | Reward: {mean_rw:.2f} | Words: {mean_w:.1f}", flush=True)

        del seqs, old, ref, old_list, ref_list, loss
        torch.cuda.empty_cache()

    if rank == 0:
        with open(out_file, "w") as jf:
            json.dump(hist, jf, indent=2)
    dist.destroy_process_group()

if __name__ == "__main__":
    world_size = torch.cuda.device_count()
    print(f"Launching 2-GPU NCCL Data Parallel Ablation across {world_size} T4 GPUs...")
    mp.spawn(run_worker, args=(world_size, True, "t4x2_std_grpo.json"), nprocs=world_size, join=True)
    mp.spawn(run_worker, args=(world_size, False, "t4x2_dr_grpo.json"), nprocs=world_size, join=True)
