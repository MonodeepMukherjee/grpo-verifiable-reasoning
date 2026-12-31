import torch

@torch.no_grad()
def generate_rollouts(model, tokenizer, prompts: list[str], group_size: int = 4, max_new_tokens: int = 256):
    model.eval()
    expanded_prompts = [p for p in prompts for _ in range(group_size)]
    inputs = tokenizer(
        expanded_prompts,
        return_tensors="pt",
        padding=True,
        padding_side="left"
    ).to(model.device)
    prompt_len = inputs["input_ids"].shape[1]
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.8,
        top_p=0.95,
        pad_token_id=tokenizer.eos_token_id,
    )
    completion_ids = outputs[:, prompt_len:]
    completions_text = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
    return outputs, prompt_len, completions_text
