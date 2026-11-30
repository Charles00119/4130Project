"""Datasets, prompts and answer scoring."""
from __future__ import annotations

import re
import string

import torch


# ---------------------------------------------------------------- WikiText
def wikitext_tokens(tok, split: str, n_tokens: int) -> torch.Tensor:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(t for t in ds["text"] if t.strip())
    # tokenise a generous prefix only; ~5 characters per token is a safe bound
    ids = tok(text[: n_tokens * 8], return_tensors="pt").input_ids[0]
    return ids[:n_tokens]


def to_windows(ids: torch.Tensor, seq_len: int, batch_size: int):
    n = (ids.numel() // seq_len) * seq_len
    windows = ids[:n].view(-1, seq_len)
    return [windows[i:i + batch_size] for i in range(0, windows.shape[0], batch_size)]


# ---------------------------------------------------------------- QA tasks
GSM8K_INSTRUCTION = (
    "Solve the problem step by step. Finish with a final line of the form "
    "'The answer is <number>'."
)
TRIVIA_INSTRUCTION = "Answer the question with just the answer, as briefly as possible."


def load_task(name: str, n: int):
    """Returns a list of dicts: {question, prompt, gold}."""
    from datasets import load_dataset

    items = []
    if name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        for row in ds.select(range(min(n, len(ds)))):
            gold = row["answer"].split("####")[-1].strip().replace(",", "")
            items.append({"question": row["question"],
                          "prompt": f"{row['question']}\n\n{GSM8K_INSTRUCTION}",
                          "gold": gold})
    elif name == "triviaqa":
        ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
        for row in ds.select(range(min(n, len(ds)))):
            ans = row["answer"]
            gold = sorted(set(ans["normalized_aliases"]) | {normalize(ans["value"])})
            items.append({"question": row["question"],
                          "prompt": f"{row['question']}\n\n{TRIVIA_INSTRUCTION}",
                          "gold": gold})
    else:
        raise ValueError(name)
    return items


MAX_NEW_TOKENS = {"gsm8k": 320, "triviaqa": 24}


def chat_prompt(tok, prompt: str) -> str:
    msgs = [{"role": "user", "content": prompt}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


# ---------------------------------------------------------------- scoring
_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def extract_number(text: str) -> str | None:
    m = re.findall(r"answer is[^\d\-]*(-?\d[\d,]*\.?\d*)", text, flags=re.I)
    cands = m if m else _NUM.findall(text)
    if not cands:
        return None
    return cands[-1].replace(",", "").rstrip(".")


def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def score(task: str, text: str, gold) -> tuple[bool, str]:
    if task == "gsm8k":
        pred = extract_number(text)
        try:
            ok = pred is not None and abs(float(pred) - float(gold)) < 1e-4
        except ValueError:
            ok = False
        return ok, pred or ""
    pred = normalize(text)
    padded = f" {pred} "
    ok = any(g and f" {g} " in padded for g in gold)
    return ok, pred
