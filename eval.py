import re
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from grpo.rewards import extract_boxed_answer, normalize_number

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_DIR = "./grpo-qwen-0.5b-lora"
NUM_EVAL = 50  # Evaluates 50 test problems (~1 min on T4)

SYSTEM_PROMPT = (
    "Solve the math problem step by step. Put your internal reasoning inside "
    "<think>...</think> tags, and place your final numerical answer inside \\boxed{}."
)

def evaluate(model, tokenizer, dataset, label: str):
    model.eval()
    correct = 0
    formatted = 0

    for item in dataset:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": item["question"]},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=384,
                do_sample=False,  # Greedy decoding for deterministic Pass@1
                pad_token_id=tokenizer.eos_token_id,
            )

        response = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        if re.search(r"<think>.*?</think>", response, flags=re.DOTALL):
            formatted += 1

        pred = normalize_number(extract_boxed_answer(response))
        truth = normalize_number(item["answer"].split("####")[-1].strip())
        if pred is not None and pred == truth:
            correct += 1

    acc = (correct / len(dataset)) * 100
    fmt = (formatted / len(dataset)) * 100
    print(f"[{label}] Pass@1 Accuracy: {acc:.1f}% ({correct}/{len(dataset)}) | <think> Format Rate: {fmt:.1f}%")
    return acc, fmt

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map="auto")
    model = PeftModel.from_pretrained(base, ADAPTER_DIR)

    test_data = load_dataset("openai/gsm8k", "main", split="test").select(range(NUM_EVAL))

    with model.disable_adapter():
        evaluate(model, tokenizer, test_data, "Base Qwen2.5-0.5B")

    evaluate(model, tokenizer, test_data, "GRPO Post-Trained")

if __name__ == "__main__":
    main()
