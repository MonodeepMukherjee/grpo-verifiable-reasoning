import re

def extract_boxed_answer(text: str):
    matches = re.findall(r"\\boxed\{([^{}]+)\}", text)
    return matches[-1].strip() if matches else None

def normalize_number(ans):
    if ans is None:
        return None
    ans = ans.replace(",", "").replace("$", "").strip()
    try:
        val = float(ans)
        return str(int(val)) if val.is_integer() else str(round(val, 4))
    except ValueError:
        return ans

def compute_rewards(completions: list[str], ground_truths: list[str]) -> list[float]:
    rewards = []
    for text, truth in zip(completions, ground_truths):
        score = 0.0
        if re.search(r"<think>.*?</think>", text, flags=re.DOTALL):
            score += 0.5
        pred = normalize_number(extract_boxed_answer(text))
        target = normalize_number(truth)
        if pred is not None and pred == target:
            score += 1.0
        rewards.append(score)
    return rewards
