import re
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL_ID)
base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map={"": 0})
model = PeftModel.from_pretrained(base, "./grpo-qwen-1.5b-lora")
arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test").select(range(100))

def eval_arc(label):
    model.eval()
    model.config.use_cache = True
    ok = 0
    for idx, item in enumerate(arc):
        choices = "\n".join(f"{l}) {t}" for l, t in zip(item["choices"]["label"], item["choices"]["text"]))
        q = f"{item['question']}\n\n{choices}\n\nReason briefly and put the final option letter (A, B, C, or D) inside \\boxed{{}}."
        prompt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        inp = tok(prompt, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=192, do_sample=False, pad_token_id=tok.eos_token_id)
        resp = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.findall(r"\\boxed\{([A-Da-d1-4])\}", resp)
        if (m[-1].upper() if m else "") == item["answerKey"].upper():
            ok += 1
        if (idx + 1) % 25 == 0:
            print(f"[{label}] ARC Progress: {idx + 1}/100", flush=True)
    print(f"[{label}] ARC-Challenge Zero-Shot Transfer: {ok}% ({ok}/100)", flush=True)

with model.disable_adapter():
    eval_arc("Base Qwen2.5-1.5B")
eval_arc("GRPO Math-Trained LoRA")
