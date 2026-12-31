import torch
import torch.nn.functional as F

def get_per_token_logps(model, input_ids, prompt_len):
    logits = model(input_ids).logits[:, :-1, :]
    targets = input_ids[:, 1:]
    log_probs = F.log_softmax(logits, dim=-1)
    token_log_probs = torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return token_log_probs[:, prompt_len - 1:]

def compute_grpo_loss(
    policy_model,
    sequence_ids: torch.Tensor,
    prompt_len: int,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    advantages: torch.Tensor,
    beta: float = 0.04,
    eps: float = 0.2
):
    policy_logps = get_per_token_logps(policy_model, sequence_ids, prompt_len)

    completion_ids = sequence_ids[:, prompt_len:]
    mask = (completion_ids != policy_model.config.pad_token_id).float()

    ratio = torch.exp(policy_logps - old_logps)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * advantages
    pg_loss = -torch.min(unclipped, clipped)

    kl_div = torch.exp(ref_logps - policy_logps) - (ref_logps - policy_logps) - 1.0

    per_token_loss = (pg_loss + beta * kl_div) * mask
    loss = (per_token_loss.sum(dim=1) / (mask.sum(dim=1) + 1e-8)).mean()

    return loss, kl_div.mean().item()
