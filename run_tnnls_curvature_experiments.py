import os
import re
import csv
import math
import json
import time
import random
import argparse
import statistics
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from collections import defaultdict
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

from typing import Optional

MODEL_LIST = [
    "gpt2",
    "distilgpt2",
    "openai-community/gpt2-medium",
    "gpt2-large",                  
    "facebook/opt-125m",
    "facebook/opt-350m",          
    "EleutherAI/pythia-160m",
    "EleutherAI/pythia-410m",    
]
DATASETS = ["gsm8k", "svamp"]


# =========================================================
# Utilities
# =========================================================

def set_seed(seed: int) -> None:
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def masked_mean(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    x = x * mask
    return x.sum() / (mask.sum() + eps)


def extract_answer(text: str) -> Optional[str]:
    if text is None:
        return None
    text = str(text).strip()

    marker_match = re.search(r"####\s*(-?\d[\d,]*\.?\d*)", text)
    if marker_match:
        return marker_match.group(1).replace(",", "")

    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    if not nums:
        return None
    return nums[-1].replace(",", "")

def extract_final_answer(text: str) -> Optional[str]:
    if text is None:
        return None

    text = str(text).strip()

    # GSM8K format
    m = re.search(r"####\s*(-?\d[\d,]*\.?\d*)", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).replace(",", "")

    # "the answer is X"
    m = re.search(
        r"(?:the\s+answer\s+is|answer\s*[:=])\s*(-?\d[\d,]*\.?\d*)",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).replace(",", "")

    # fallback: last number
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    if nums:
        return nums[-1].replace(",", "")

    return None


def safe_to_float(x: Optional[str]) -> Optional[float]:
    if x is None:
        return None
    try:
        return float(x)
    except Exception:
        return None


def numeric_equal(a: Optional[str], b: Optional[str], tol: float = 1e-6) -> bool:
    fa = safe_to_float(a)
    fb = safe_to_float(b)
    if fa is not None and fb is not None:
        return abs(fa - fb) < tol
    return a == b


def split_reasoning_steps(text: str) -> List[str]:
    """
    Robust step splitter for generated reasoning.
    Handles:
    - newline-separated reasoning
    - numbered steps
    - sentences if there are no line breaks
    """
    if text is None:
        return []

    text = str(text).strip()
    if not text:
        return []

    # First try line-based splitting
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) >= 2:
        return lines

    # Then try numbered-step splitting
    numbered = re.split(r"(?:^|\s)(?:Step\s*\d+[:.)-]?|\d+[:.)-])\s*", text)
    numbered = [x.strip() for x in numbered if x.strip()]
    if len(numbered) >= 2:
        return numbered

    # Fallback: sentence splitting
    sents = re.split(r"(?<=[.!?])\s+", text)
    sents = [s.strip() for s in sents if s.strip()]
    return sents if sents else [text]


def extract_step_value(step_text: str) -> Optional[str]:
    """
    Extract the last numeric value mentioned in a step.
    """
    nums = re.findall(r"-?\d[\d,]*\.?\d*", step_text)
    if not nums:
        return None
    return nums[-1].replace(",", "")


def build_gold_step_trace(example: Dict) -> List[str]:
    """
    Build a pseudo step trace from the gold solution.
    For GSM8K, the answer field often includes worked steps.
    For SVAMP, there may be fewer explicit steps; this still extracts lines/sentences.
    """
    gold = str(example["gold_answer"])
    # Remove final answer marker for step tracing, keep full text if no marker exists
    gold_wo_marker = re.sub(r"####\s*-?\d[\d,]*\.?\d*", "", gold).strip()
    steps = split_reasoning_steps(gold_wo_marker)
    return steps


def compare_steps(pred_steps: List[str], gold_steps: List[str]) -> List[int]:
    """
    Step-wise correctness:
    step i is marked correct if the extracted numeric value from the predicted step
    matches the extracted numeric value from the corresponding gold step.

    If either side has no numeric value, mark as 0.
    """
    n = min(len(pred_steps), len(gold_steps))
    out = []
    for i in range(n):
        p = extract_step_value(pred_steps[i])
        g = extract_step_value(gold_steps[i])
        out.append(1 if numeric_equal(p, g) else 0)
    return out


def cumulative_error_curve(step_correctness: List[int]) -> List[float]:
    """
    Convert [1,0,1,...] into cumulative error rate at each step.
    """
    curve = []
    errors = 0
    for i, c in enumerate(step_correctness, start=1):
        if c == 0:
            errors += 1
        curve.append(errors / i)
    return curve


def pearson_corr(x: List[float], y: List[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        return float("nan")
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    denx = math.sqrt(sum((a - mx) ** 2 for a in x))
    deny = math.sqrt(sum((b - my) ** 2 for b in y))
    if denx == 0 or deny == 0:
        return float("nan")
    return num / (denx * deny)

def safe_float(x: Optional[str]) -> Optional[float]:
    if x is None:
        return None
    try:
        return float(x)
    except Exception:
        return None


def numeric_exact_match(pred_text: str, gold_text: str) -> bool:
    pred_ans = extract_final_answer(pred_text)
    gold_ans = extract_final_answer(gold_text)

    if pred_ans is None or gold_ans is None:
        return False

    try:
        return abs(float(pred_ans) - float(gold_ans)) < 1e-6
    except Exception:
        return pred_ans == gold_ans


def write_csv_row(csv_path: str, row: Dict) -> None:
    file_exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def mean_std(values: List[float]) -> Tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


# =========================================================
# Config
# =========================================================

@dataclass
class Config:
    model_name: str = "gpt2"
    max_len: int = 128
    batch_size: int = 4
    lr: float = 5e-5
    epochs: int = 3
    train_subset: int = 2000
    val_subset: int = 300
    em_eval_subset: int = 100
    max_new_tokens: int = 128

    seeds: Tuple[int, ...] = (1, 2, 3)

    # Regularization weights
    lambda_traj: float = 0.05
    lambda_dir: float = 0.02
    lambda_metric: float = 0.01

    # CAP
    tau: float = 0.5
    cap_alpha: float = 0.25

    # Infrastructure
    output_dir: str = "tnnls_curvature_results"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Mixed precision
    use_amp: bool = True if torch.cuda.is_available() else False

    # Save model checkpoints
    save_checkpoints: bool = True


# =========================================================
# Dataset builders
# =========================================================

def build_datasets_and_tokenizer(cfg, dataset_name):
    if dataset_name == "gsm8k":
        dataset = load_dataset("gsm8k", "main")
        train_data = dataset["train"].select(range(cfg.train_subset))
        val_data = dataset["test"].select(range(cfg.val_subset))
        em_eval_data = dataset["test"].select(range(cfg.em_eval_subset))

    elif dataset_name == "svamp":
        dataset = load_dataset("ChilleD/SVAMP")

        # Adjust these keys if your installed SVAMP version differs
        train_split = "train" if "train" in dataset else list(dataset.keys())[0]
        test_split = "test" if "test" in dataset else list(dataset.keys())[-1]

        train_data = dataset[train_split].select(range(min(cfg.train_subset, len(dataset[train_split]))))
        val_data = dataset[test_split].select(range(min(cfg.val_subset, len(dataset[test_split]))))
        em_eval_data = dataset[test_split].select(range(min(cfg.em_eval_subset, len(dataset[test_split]))))

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    return train_data, val_data, em_eval_data

def format_answer_for_training(example: Dict) -> str:
    """
    Returns a training target string aligned with evaluation format.

    GSM8K:
        Usually already contains worked reasoning plus '#### final_answer'.
        Keep it as-is if present; otherwise append a final-answer marker.

    SVAMP:
        Usually only has a final numeric answer. We format it as:
            #### <final_answer>
    """
    if "question" in example and "answer" in example:
        ans = str(example["answer"]).strip()
        if "####" in ans:
            return ans

        final_ans = extract_final_answer(ans)
        if final_ans is not None:
            return f"{ans}\n#### {final_ans}"

        return ans

    if "Body" in example and "Question" in example:
        final_ans = str(example.get("Answer", "")).strip()
        return f"#### {final_ans}"

    raise KeyError(f"Unsupported example format: {example.keys()}")


def build_train_dataset(raw_ds, tokenizer, cfg):
    def get_question_and_answer(example):
        if "question" in example and "answer" in example:
            question = example["question"]
            answer = format_answer_for_training(example)
            return question, answer

        if "Body" in example and "Question" in example:
            question = f"{example['Body']} {example['Question']}".strip()
            answer = format_answer_for_training(example)
            return question, answer

        raise KeyError(f"Unsupported example format: {example.keys()}")

    def preprocess(example):
        question, answer = get_question_and_answer(example)

        prompt = (
            "Solve the following problem step by step.\n"
            "End your response with '#### <final answer>'.\n\n"
            f"Question: {question.strip()}\n"
            "Answer:"
        )

        full_text = prompt + " " + answer.strip()

        tok_full = tokenizer(
            full_text,
            truncation=True,
            padding="max_length",
            max_length=cfg.max_len,
        )
        tok_prompt = tokenizer(
            prompt,
            truncation=True,
            padding=False,
            max_length=cfg.max_len,
        )

        input_ids = tok_full["input_ids"]
        attention_mask = tok_full["attention_mask"]
        labels = input_ids.copy()

        prompt_len = len(tok_prompt["input_ids"])
        prompt_len = min(prompt_len, cfg.max_len)
        labels[:prompt_len] = [-100] * prompt_len

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    ds = raw_ds.map(preprocess)
    ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return ds

def build_em_eval_examples(raw_ds):
    examples = []

    for ex in raw_ds:
        if "question" in ex and "answer" in ex:
            question = ex["question"]
            gold_answer = format_answer_for_training(ex)

        elif "Body" in ex and "Question" in ex:
            question = f"{ex['Body']} {ex['Question']}".strip()
            gold_answer = format_answer_for_training(ex)

        else:
            raise KeyError(f"Unsupported example format: {ex.keys()}")

        prompt = (
            "Solve the following problem step by step.\n"
            "End your response with '#### <final answer>'.\n\n"
            f"Question: {question.strip()}\n"
            "Answer:"
        )

        examples.append({
            "prompt": prompt,
            "gold_answer": gold_answer,
            "question": question,
        })

    return examples


# =========================================================
# Geometric losses
# =========================================================

def trajectory_curvature_loss(hidden_states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    K(gamma): squared discrete acceleration
    hidden_states: (B, T, D)
    mask: (B, T)
    """
    v = hidden_states[:, 1:, :] - hidden_states[:, :-1, :]
    a = v[:, 1:, :] - v[:, :-1, :]  # (B, T-2, D)
    valid_mask = mask[:, 2:].float()
    a_norm_sq = (a ** 2).sum(dim=-1)
    return masked_mean(a_norm_sq, valid_mask)


def directional_curvature_loss(hidden_states: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Directional curvature proxy:
        ||v_t - u_t||^2 / (||u_t||^2 ||v_t||^2 + eps)
    """
    u = hidden_states[:, 1:-1, :] - hidden_states[:, :-2, :]
    v = hidden_states[:, 2:, :] - hidden_states[:, 1:-1, :]

    num = ((v - u) ** 2).sum(dim=-1)
    denom = (u.norm(dim=-1) ** 2) * (v.norm(dim=-1) ** 2) + eps
    kappa = num / denom

    valid_mask = mask[:, 2:].float()
    return masked_mean(kappa, valid_mask)


def metric_smoothness_loss(hidden_states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Distinct practical surrogate for local metric smoothness.
    Penalizes changes in step-length magnitude rather than acceleration itself.

        C_t surrogate ~ (||v_t|| - ||v_{t-1}||)^2

    This is intentionally different from trajectory curvature.
    """
    v = hidden_states[:, 1:, :] - hidden_states[:, :-1, :]       # (B, T-1, D)
    step_norms = v.norm(dim=-1)                                  # (B, T-1)
    delta_norms = step_norms[:, 1:] - step_norms[:, :-1]         # (B, T-2)

    valid_mask = mask[:, 2:].float()
    loss = delta_norms ** 2
    return masked_mean(loss, valid_mask)


@torch.no_grad()
def compute_teacher_forced_geometry_metrics(hidden_states: torch.Tensor, mask: torch.Tensor) -> Dict[str, float]:
    """
    Metrics under teacher-forced forward pass on validation set.
    """
    v = hidden_states[:, 1:, :] - hidden_states[:, :-1, :]
    a = v[:, 1:, :] - v[:, :-1, :]
    valid_mask = mask[:, 2:].float()

    mean_drift = masked_mean(a.norm(dim=-1), valid_mask).item()
    mean_traj_sq = masked_mean((a ** 2).sum(dim=-1), valid_mask).item()

    u = hidden_states[:, 1:-1, :] - hidden_states[:, :-2, :]
    v2 = hidden_states[:, 2:, :] - hidden_states[:, 1:-1, :]
    num = ((v2 - u) ** 2).sum(dim=-1)
    denom = (u.norm(dim=-1) ** 2) * (v2.norm(dim=-1) ** 2) + 1e-8
    mean_kappa = masked_mean(num / denom, valid_mask).item()

    step_norms = v.norm(dim=-1)
    delta_norms = (step_norms[:, 1:] - step_norms[:, :-1]) ** 2
    mean_metric = masked_mean(delta_norms, valid_mask).item()

    return {
        "mean_drift": mean_drift,
        "mean_traj_sq": mean_traj_sq,
        "mean_kappa": mean_kappa,
        "mean_metric_smoothness": mean_metric,
    }


# =========================================================
# Variant controls
# =========================================================

def get_variant_settings(variant: str, cfg: Config) -> Dict[str, float]:
    """
    Supported variants:
        baseline
        traj_only
        dir_only
        metric_only
        traj_dir
        full
        full_cap
    """
    settings = {
        "lambda_traj": 0.0,
        "lambda_dir": 0.0,
        "lambda_metric": 0.0,
        "use_cap": False,
    }

    if variant == "baseline":
        pass
    elif variant == "traj_only":
        settings["lambda_traj"] = cfg.lambda_traj
    elif variant == "dir_only":
        settings["lambda_dir"] = cfg.lambda_dir
    elif variant == "metric_only":
        settings["lambda_metric"] = cfg.lambda_metric
    elif variant == "traj_dir":
        settings["lambda_traj"] = cfg.lambda_traj
        settings["lambda_dir"] = cfg.lambda_dir
    elif variant == "full":
        settings["lambda_traj"] = cfg.lambda_traj
        settings["lambda_dir"] = cfg.lambda_dir
        settings["lambda_metric"] = cfg.lambda_metric
    elif variant == "full_cap":
        settings["lambda_traj"] = cfg.lambda_traj
        settings["lambda_dir"] = cfg.lambda_dir
        settings["lambda_metric"] = cfg.lambda_metric
        settings["use_cap"] = True
    else:
        raise ValueError(f"Unknown variant: {variant}")

    return settings


# =========================================================
# Training / validation
# =========================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    scaler,
    cfg: Config,
    variant_settings: Dict[str, float],
) -> Dict[str, float]:
    model.train()

    totals = {
        "loss": 0.0,
        "task_loss": 0.0,
        "traj_loss": 0.0,
        "dir_loss": 0.0,
        "metric_loss": 0.0,
    }

    for batch in loader:
        input_ids = batch["input_ids"].to(cfg.device)
        attention_mask = batch["attention_mask"].to(cfg.device)
        labels = batch["labels"].to(cfg.device)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=cfg.use_amp):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                output_hidden_states=True,
                return_dict=True,
            )
            task_loss = outputs.loss
            hidden_states = outputs.hidden_states[-1]

            traj_loss = trajectory_curvature_loss(hidden_states, attention_mask)
            dir_loss = directional_curvature_loss(hidden_states, attention_mask)
            metric_loss = metric_smoothness_loss(hidden_states, attention_mask)

            loss = (
                task_loss
                + variant_settings["lambda_traj"] * traj_loss
                + variant_settings["lambda_dir"] * dir_loss
                + variant_settings["lambda_metric"] * metric_loss
            )

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        totals["loss"] += loss.item()
        totals["task_loss"] += task_loss.item()
        totals["traj_loss"] += traj_loss.item()
        totals["dir_loss"] += dir_loss.item()
        totals["metric_loss"] += metric_loss.item()

    n = len(loader)
    return {k: v / n for k, v in totals.items()}


@torch.no_grad()
def evaluate_teacher_forced(model, loader, cfg: Config) -> Dict[str, float]:
    model.eval()

    total_loss = 0.0
    total_drift = 0.0
    total_traj = 0.0
    total_kappa = 0.0
    total_metric = 0.0
    n = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(cfg.device)
        attention_mask = batch["attention_mask"].to(cfg.device)
        labels = batch["labels"].to(cfg.device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = outputs.hidden_states[-1]
        metrics = compute_teacher_forced_geometry_metrics(hidden_states, attention_mask)

        total_loss += outputs.loss.item()
        total_drift += metrics["mean_drift"]
        total_traj += metrics["mean_traj_sq"]
        total_kappa += metrics["mean_kappa"]
        total_metric += metrics["mean_metric_smoothness"]
        n += 1

    avg_loss = total_loss / n
    ppl = math.exp(avg_loss) if avg_loss < 20 else float("inf")

    return {
        "val_loss": avg_loss,
        "perplexity": ppl,
        "mean_drift": total_drift / n,
        "mean_traj_sq": total_traj / n,
        "mean_kappa": total_kappa / n,
        "mean_metric_smoothness": total_metric / n,
    }


# =========================================================
# CAP-aware generation for exact match
# =========================================================

@torch.no_grad()
def generate_with_optional_cap(
    model,
    tokenizer,
    prompt: str,
    cfg: Config,
    use_cap: bool = False,
) -> str:
    """
    Practical CAP approximation at inference time.

    Since directly projecting hidden states back into a stable manifold inside
    HuggingFace generation is cumbersome without modifying model internals,
    this implementation applies a stable approximation:
      - generate token-by-token
      - monitor local latent curvature from last-layer hidden states
      - if curvature exceeds tau, smooth the next-token logits with the previous
        step logits, reducing abrupt state transitions

    This provides a tractable inference-time stabilizer for experiments.
    """
    model.eval()

    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=cfg.max_len)
    input_ids = enc["input_ids"].to(cfg.device)
    attention_mask = enc["attention_mask"].to(cfg.device)

    # Initial forward on prompt
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=True,
        output_hidden_states=True,
        return_dict=True,
    )
    past_key_values = outputs.past_key_values
    hidden_prompt = outputs.hidden_states[-1][0]  # (T_prompt, D)
    logits = outputs.logits[:, -1, :]             # (1, V)

    generated_ids = []
    latent_history = [hidden_prompt[i].detach().clone() for i in range(hidden_prompt.size(0))]
    prev_logits = logits.detach().clone()

    next_token = torch.argmax(logits, dim=-1, keepdim=True)  # (1,1)

    for _ in range(cfg.max_new_tokens):
        token_id = next_token.item()
        if token_id == tokenizer.eos_token_id:
            break

        generated_ids.append(token_id)

        outputs = model(
            input_ids=next_token,
            past_key_values=past_key_values,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )
        past_key_values = outputs.past_key_values
        logits = outputs.logits[:, -1, :]                      # (1, V)
        current_h = outputs.hidden_states[-1][0, -1, :].detach().clone()
        latent_history.append(current_h)

        if use_cap and len(latent_history) >= 3:
            h_tm2 = latent_history[-3]
            h_tm1 = latent_history[-2]
            h_t = latent_history[-1]

            u = h_tm1 - h_tm2
            v = h_t - h_tm1

            num = ((v - u) ** 2).sum()
            denom = (u.norm() ** 2) * (v.norm() ** 2) + 1e-8
            kappa = (num / denom).item()

            if kappa > cfg.tau:
                logits = (1.0 - cfg.cap_alpha) * logits + cfg.cap_alpha * prev_logits

        prev_logits = logits.detach().clone()
        next_token = torch.argmax(logits, dim=-1, keepdim=True)

    gen_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return gen_text.strip()
@torch.no_grad()
def generate_with_trace(
    model,
    tokenizer,
    prompt: str,
    cfg,
    use_cap: bool = False,
) -> Dict:
    """
    Generates text token by token and records token-level latent drift.
    """
    model.eval()

    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=cfg.max_len)
    input_ids = enc["input_ids"].to(cfg.device)
    attention_mask = enc["attention_mask"].to(cfg.device)

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=True,
        output_hidden_states=True,
        return_dict=True,
    )

    past_key_values = outputs.past_key_values
    logits = outputs.logits[:, -1, :]
    hidden_prompt = outputs.hidden_states[-1][0]  # (T_prompt, D)

    latent_history = [hidden_prompt[i].detach().clone() for i in range(hidden_prompt.size(0))]
    prev_logits = logits.detach().clone()

    generated_ids = []
    token_drifts = []
    token_kappas = []

    next_token = torch.argmax(logits, dim=-1, keepdim=True)

    for _ in range(cfg.max_new_tokens):
        token_id = next_token.item()
        if token_id == tokenizer.eos_token_id:
            break

        generated_ids.append(token_id)

        outputs = model(
            input_ids=next_token,
            past_key_values=past_key_values,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )
        past_key_values = outputs.past_key_values
        logits = outputs.logits[:, -1, :]
        current_h = outputs.hidden_states[-1][0, -1, :].detach().clone()
        latent_history.append(current_h)

        if len(latent_history) >= 3:
            h_tm2 = latent_history[-3]
            h_tm1 = latent_history[-2]
            h_t = latent_history[-1]

            u = h_tm1 - h_tm2
            v = h_t - h_tm1
            a = h_t - 2 * h_tm1 + h_tm2

            drift = a.norm().item()
            num = ((v - u) ** 2).sum().item()
            denom = ((u.norm().item() ** 2) * (v.norm().item() ** 2)) + 1e-8
            kappa = num / denom

            token_drifts.append(drift)
            token_kappas.append(kappa)

            if use_cap and kappa > cfg.tau:
                logits = (1.0 - cfg.cap_alpha) * logits + cfg.cap_alpha * prev_logits

        prev_logits = logits.detach().clone()
        next_token = torch.argmax(logits, dim=-1, keepdim=True)

    gen_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    return {
        "generated_text": gen_text,
        "token_drifts": token_drifts,
        "token_kappas": token_kappas,
    }

@torch.no_grad()
def evaluate_reasoning_dynamics(
    model,
    tokenizer,
    eval_examples: List[Dict],
    cfg,
    use_cap: bool = False,
    output_dir: Optional[str] = None,
    tag: str = "default",
) -> Dict:
    """
    Computes:
    - step-wise correctness
    - cumulative error accumulation curve
    - drift/error correlation
    - drift grouped by correct vs incorrect answers
    """
    per_example_rows = []

    all_final_correct = []
    all_mean_drifts = []
    all_mean_kappas = []

    step_accumulator = defaultdict(list)
    error_curve_accumulator = defaultdict(list)

    for idx, ex in enumerate(eval_examples):
        trace = generate_with_trace(
            model=model,
            tokenizer=tokenizer,
            prompt=ex["prompt"],
            cfg=cfg,
            use_cap=use_cap,
        )

        pred_text = trace["generated_text"]
        pred_answer = extract_final_answer(pred_text)
        gold_answer = extract_final_answer(ex["gold_answer"])
        final_correct = 1 if numeric_exact_match(pred_text, ex["gold_answer"]) else 0

        pred_steps = split_reasoning_steps(pred_text)
        gold_steps = build_gold_step_trace(ex)
        step_correctness = compare_steps(pred_steps, gold_steps)
        error_curve = cumulative_error_curve(step_correctness)

        mean_drift = float(sum(trace["token_drifts"]) / len(trace["token_drifts"])) if trace["token_drifts"] else 0.0
        mean_kappa = float(sum(trace["token_kappas"]) / len(trace["token_kappas"])) if trace["token_kappas"] else 0.0

        all_final_correct.append(final_correct)
        all_mean_drifts.append(mean_drift)
        all_mean_kappas.append(mean_kappa)

        for s_idx, val in enumerate(step_correctness, start=1):
            step_accumulator[s_idx].append(val)

        for s_idx, val in enumerate(error_curve, start=1):
            error_curve_accumulator[s_idx].append(val)

        per_example_rows.append({
            "example_id": idx,
            "question": ex["question"],
            "gold_answer": ex["gold_answer"],
            "pred_text": pred_text,
            "pred_answer": pred_answer,
            "gold_final_answer": gold_answer,
            "final_correct": final_correct,
            "num_pred_steps": len(pred_steps),
            "num_gold_steps": len(gold_steps),
            "mean_drift": mean_drift,
            "mean_kappa": mean_kappa,
        })

    step_accuracy = {
        step_idx: (sum(vals) / len(vals) if len(vals) > 0 else 0.0)
        for step_idx, vals in step_accumulator.items()
    }

    error_accumulation = {
        step_idx: (sum(vals) / len(vals) if len(vals) > 0 else 0.0)
        for step_idx, vals in error_curve_accumulator.items()
    }

    drift_vs_correct_corr = pearson_corr(all_mean_drifts, all_final_correct)
    kappa_vs_correct_corr = pearson_corr(all_mean_kappas, all_final_correct)

    correct_drifts = [d for d, c in zip(all_mean_drifts, all_final_correct) if c == 1]
    incorrect_drifts = [d for d, c in zip(all_mean_drifts, all_final_correct) if c == 0]

    mean_drift_correct = sum(correct_drifts) / len(correct_drifts) if correct_drifts else 0.0
    mean_drift_incorrect = sum(incorrect_drifts) / len(incorrect_drifts) if incorrect_drifts else 0.0

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)

        # Per-example CSV
        per_example_csv = os.path.join(output_dir, f"{tag}_reasoning_examples.csv")
        with open(per_example_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_example_rows[0].keys()) if per_example_rows else [])
            if per_example_rows:
                writer.writeheader()
                writer.writerows(per_example_rows)

        # Step accuracy CSV
        step_csv = os.path.join(output_dir, f"{tag}_step_accuracy.csv")
        with open(step_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["step_idx", "step_accuracy"])
            for k in sorted(step_accuracy.keys()):
                writer.writerow([k, step_accuracy[k]])

        # Error accumulation CSV
        err_csv = os.path.join(output_dir, f"{tag}_error_accumulation.csv")
        with open(err_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["step_idx", "cumulative_error_rate"])
            for k in sorted(error_accumulation.keys()):
                writer.writerow([k, error_accumulation[k]])

    return {
        "step_accuracy": step_accuracy,
        "error_accumulation": error_accumulation,
        "drift_vs_correct_corr": drift_vs_correct_corr,
        "kappa_vs_correct_corr": kappa_vs_correct_corr,
        "mean_drift_correct": mean_drift_correct,
        "mean_drift_incorrect": mean_drift_incorrect,
        "num_examples": len(eval_examples),
    }
# =========================================================
# Run a single experiment
# =========================================================
def safe_name(text: str) -> str:
    return str(text).replace("/", "_").replace("\\", "_").replace(" ", "_")

def run_single_experiment(
    cfg: Config,
    model_name: str,
    dataset_name: str,
    variant: str,
    seed: int,
    tokenizer,
    train_loader,
    val_loader,
    em_eval_examples,
) -> Dict:
    set_seed(seed)
    print(f"\n[INFO] model={model_name} dataset={dataset_name} variant={variant} seed={seed}")

    variant_settings = get_variant_settings(variant, cfg)

    safe_model_name = safe_name(model_name)
    safe_dataset_name = safe_name(dataset_name)

    run_name = f"{safe_model_name}_{safe_dataset_name}_{variant}_seed{seed}"
    run_dir = os.path.join(cfg.output_dir, run_name)
    ensure_dir(run_dir)

    model = AutoModelForCausalLM.from_pretrained(
    model_name,
    use_safetensors=True,
    ).to(cfg.device)
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.use_amp)

    best_val = float("inf")
    best_ckpt = os.path.join(run_dir, "best_model.pt")

    epoch_rows = []

    for epoch in range(1, cfg.epochs + 1):
        start = time.time()

        train_stats = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            cfg=cfg,
            variant_settings=variant_settings,
        )

        val_stats = evaluate_teacher_forced(model, val_loader, cfg)

        elapsed = time.time() - start

        row = {
            "run_name": run_name,
            "model_name": model_name,
            "dataset": dataset_name,
            "variant": variant,
            "seed": seed,
            "epoch": epoch,
            "train_subset": cfg.train_subset,
            "val_subset": cfg.val_subset,
            "lambda_traj": variant_settings["lambda_traj"],
            "lambda_dir": variant_settings["lambda_dir"],
            "lambda_metric": variant_settings["lambda_metric"],
            "use_cap": variant_settings["use_cap"],
            "tau": cfg.tau,
            "cap_alpha": cfg.cap_alpha,
            "train_loss": train_stats["loss"],
            "train_task_loss": train_stats["task_loss"],
            "train_traj_loss": train_stats["traj_loss"],
            "train_dir_loss": train_stats["dir_loss"],
            "train_metric_loss": train_stats["metric_loss"],
            "val_loss": val_stats["val_loss"],
            "perplexity": val_stats["perplexity"],
            "mean_drift": val_stats["mean_drift"],
            "mean_traj_sq": val_stats["mean_traj_sq"],
            "mean_kappa": val_stats["mean_kappa"],
            "mean_metric_smoothness": val_stats["mean_metric_smoothness"],
            "epoch_time_sec": elapsed,
        }

        epoch_rows.append(row)
        write_csv_row(os.path.join(cfg.output_dir, "epoch_results.csv"), row)

        print(f"\n[{run_name}] Epoch {epoch}")
        print("Train:", train_stats)
        print("Val  :", val_stats)

        if val_stats["val_loss"] < best_val:
            best_val = val_stats["val_loss"]
            if cfg.save_checkpoints:
                torch.save(model.state_dict(), best_ckpt)

    if cfg.save_checkpoints and os.path.exists(best_ckpt):
        model.load_state_dict(torch.load(best_ckpt, map_location=cfg.device))

    em_stats = evaluate_exact_match(
        model=model,
        tokenizer=tokenizer,
        eval_examples=em_eval_examples,
        cfg=cfg,
        use_cap=variant_settings["use_cap"],
    )
    reasoning_stats = evaluate_reasoning_dynamics(
        model=model,
        tokenizer=tokenizer,
        eval_examples=em_eval_examples, 
        cfg=cfg,
        use_cap=variant_settings["use_cap"],
        output_dir=run_dir,
        tag=f"{safe_model_name}_{safe_dataset_name}_{variant}_seed{seed}",
    )

    best_epoch = min(epoch_rows, key=lambda x: x["val_loss"])
    final_row = best_epoch.copy()

    final_row.update({
        "best_val_loss": best_val,
        "exact_match": em_stats["exact_match"],
        "answer_extraction_rate": em_stats["answer_extraction_rate"],  #  ADD THIS
        "em_correct": em_stats["em_correct"],
        "em_total": em_stats["em_total"],
        "model_name": model_name,
        "dataset": dataset_name,
        "drift_vs_correct_corr": reasoning_stats["drift_vs_correct_corr"],
        "kappa_vs_correct_corr": reasoning_stats["kappa_vs_correct_corr"],
        "mean_drift_correct": reasoning_stats["mean_drift_correct"],
        "mean_drift_incorrect": reasoning_stats["mean_drift_incorrect"],
    })
    write_csv_row(os.path.join(cfg.output_dir, "final_results.csv"), final_row)

    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({
            "cfg": asdict(cfg),
            "model_name": model_name,
            "dataset": dataset_name,
            "variant_settings": variant_settings,
            "final_result": final_row,
        }, f, indent=2)

    del model
    torch.cuda.empty_cache()

    return final_row

def evaluate_exact_match(
    model,
    tokenizer,
    eval_examples,
    cfg,
    use_cap: bool = False,
):
    correct = 0
    total = 0
    extracted = 0

    for ex in eval_examples:
        pred = generate_with_optional_cap(
            model=model,
            tokenizer=tokenizer,
            prompt=ex["prompt"],
            cfg=cfg,
            use_cap=use_cap,
        )

        pred_ans = extract_final_answer(pred)
        gold_ans = extract_final_answer(ex["gold_answer"])
        

        if pred_ans is not None:
            extracted += 1

        if pred_ans is not None and gold_ans is not None:
            try:
                if abs(float(pred_ans) - float(gold_ans)) < 1e-6:
                    correct += 1
            except Exception:
                if pred_ans == gold_ans:
                    correct += 1

        total += 1

    return {
        "exact_match": correct / total if total > 0 else 0.0,
        "answer_extraction_rate": extracted / total if total > 0 else 0.0,
        "em_correct": correct,
        "em_total": total,
    }
# =========================================================
# Aggregate results across seeds
# =========================================================

def aggregate_final_results(final_results, output_dir):
    grouped = defaultdict(list)

    for r in final_results:
        key = (r["model_name"], r["dataset"], r["variant"])
        grouped[key].append(r)

    summary_rows = []

    for (model_name, dataset_name, variant), rows in grouped.items():

        def safe_mean_std(key):
            vals = []
            for r in rows:
                v = r.get(key, None)
                if v is not None:
                    vals.append(float(v))

            if len(vals) == 0:
                return 0.0, 0.0

            return float(np.mean(vals)), float(np.std(vals))

        val_loss_mean, val_loss_std = safe_mean_std("best_val_loss")
        ppl_mean, ppl_std = safe_mean_std("perplexity")
        drift_mean, drift_std = safe_mean_std("mean_drift")
        kappa_mean, kappa_std = safe_mean_std("mean_kappa")
        em_mean, em_std = safe_mean_std("exact_match")
        extraction_mean, extraction_std = safe_mean_std("answer_extraction_rate")

        drift_corr_mean, drift_corr_std = safe_mean_std("drift_vs_correct_corr")
        kappa_corr_mean, kappa_corr_std = safe_mean_std("kappa_vs_correct_corr")
        drift_correct_mean, drift_correct_std = safe_mean_std("mean_drift_correct")
        drift_incorrect_mean, drift_incorrect_std = safe_mean_std("mean_drift_incorrect")

        summary = {
            "model_name": model_name,
            "dataset": dataset_name,
            "variant": variant,
            "best_val_loss_mean": val_loss_mean,
            "best_val_loss_std": val_loss_std,
            "perplexity_mean": ppl_mean,
            "perplexity_std": ppl_std,
            "mean_drift_mean": drift_mean,
            "mean_drift_std": drift_std,
            "mean_kappa_mean": kappa_mean,
            "mean_kappa_std": kappa_std,
            "exact_match_mean": em_mean,
            "exact_match_std": em_std,
            "answer_extraction_rate_mean": extraction_mean,
            "answer_extraction_rate_std": extraction_std,
            "drift_vs_correct_corr_mean": drift_corr_mean,
            "drift_vs_correct_corr_std": drift_corr_std,
            "kappa_vs_correct_corr_mean": kappa_corr_mean,
            "kappa_vs_correct_corr_std": kappa_corr_std,
            "mean_drift_correct_mean": drift_correct_mean,
            "mean_drift_correct_std": drift_correct_std,
            "mean_drift_incorrect_mean": drift_incorrect_mean,
            "mean_drift_incorrect_std": drift_incorrect_std,
        }

        summary_rows.append(summary)
        write_csv_row(os.path.join(output_dir, "summary_results.csv"), summary)

    summary_rows = sorted(
        summary_rows,
        key=lambda x: (x["model_name"], x["dataset"], x["variant"])
    )
    return summary_rows
def print_summary_table(summary_rows):
    print("\n" + "=" * 176)
    print("AGGREGATED SUMMARY (mean ± std across seeds)")
    print("=" * 176)

    header = (
        f"{'Model':<22}"
        + f"{'Dataset':<12}"
        + f"{'Variant':<14}"
        + f"{'ValLoss':>16}"
        + f"{'PPL':>16}"
        + f"{'Drift':>16}"
        + f"{'Kappa':>16}"
        + f"{'EM':>16}"
        + f"{'Extract':>16}"
    )
    print(header)
    print("-" * len(header))

    for row in summary_rows:
        model_str = f"{row['model_name']:<22}"
        dataset_str = f"{row['dataset']:<12}"
        variant_str = f"{row['variant']:<14}"
        valloss_str = f"{row['best_val_loss_mean']:.4f}±{row['best_val_loss_std']:.4f}".rjust(16)
        ppl_str = f"{row['perplexity_mean']:.2f}±{row['perplexity_std']:.2f}".rjust(16)
        drift_str = f"{row['mean_drift_mean']:.4f}±{row['mean_drift_std']:.4f}".rjust(16)
        kappa_str = f"{row['mean_kappa_mean']:.4f}±{row['mean_kappa_std']:.4f}".rjust(16)
        em_str = f"{row['exact_match_mean']:.4f}±{row['exact_match_std']:.4f}".rjust(16)
        ex_str = f"{row['answer_extraction_rate_mean']:.4f}±{row['answer_extraction_rate_std']:.4f}".rjust(16)

        print(model_str + dataset_str + variant_str + valloss_str + ppl_str + drift_str + kappa_str + em_str + ex_str)

def print_reasoning_summary(summary_rows):
    print("\n" + "=" * 140)
    print("REASONING DYNAMICS SUMMARY")
    print("=" * 140)

    header = (
        f"{'Model':<14}"
        + f"{'Dataset':<12}"
        + f"{'Variant':<14}"
        + f"{'DriftCorr':>16}"
        + f"{'KappaCorr':>16}"
        + f"{'Drift@Correct':>18}"
        + f"{'Drift@Incorrect':>18}"
    )
    print(header)
    print("-" * len(header))

    for row in summary_rows:
        model_str = f"{row['model_name']:<14}"
        dataset_str = f"{row['dataset']:<12}"
        variant_str = f"{row['variant']:<14}"
        dc_str = f"{row['drift_vs_correct_corr_mean']:.4f}±{row['drift_vs_correct_corr_std']:.4f}".rjust(16)
        kc_str = f"{row['kappa_vs_correct_corr_mean']:.4f}±{row['kappa_vs_correct_corr_std']:.4f}".rjust(16)
        d1_str = f"{row['mean_drift_correct_mean']:.4f}±{row['mean_drift_correct_std']:.4f}".rjust(18)
        d0_str = f"{row['mean_drift_incorrect_mean']:.4f}±{row['mean_drift_incorrect_std']:.4f}".rjust(18)

        print(model_str + dataset_str + variant_str + dc_str + kc_str + d1_str + d0_str)
# =========================================================
# Main
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_name", type=str, default="gpt2")
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--epochs", type=int, default=3)

    parser.add_argument("--train_subset", type=int, default=2000)
    parser.add_argument("--val_subset", type=int, default=300)
    parser.add_argument("--em_eval_subset", type=int, default=100)
    parser.add_argument("--max_new_tokens", type=int, default=64)

    parser.add_argument("--lambda_traj", type=float, default=0.05)
    parser.add_argument("--lambda_dir", type=float, default=0.02)
    parser.add_argument("--lambda_metric", type=float, default=0.01)

    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--cap_alpha", type=float, default=0.25)

    parser.add_argument("--output_dir", type=str, default="tnnls_curvature_results")
    parser.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))

    parser.add_argument(
        "--variants",
        type=str,
        nargs="+",
        default=["baseline", "traj_only", "dir_only", "metric_only", "traj_dir", "full", "full_cap"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])

    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--no_save_checkpoints", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()

    cfg = Config(
        model_name=args.model_name,  # kept for compatibility, but model loop will override it
        max_len=args.max_len,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        train_subset=args.train_subset,
        val_subset=args.val_subset,
        em_eval_subset=args.em_eval_subset,
        max_new_tokens=args.max_new_tokens,
        seeds=tuple(args.seeds),
        lambda_traj=args.lambda_traj,
        lambda_dir=args.lambda_dir,
        lambda_metric=args.lambda_metric,
        tau=args.tau,
        cap_alpha=args.cap_alpha,
        output_dir=args.output_dir,
        device=args.device,
        use_amp=(not args.no_amp and torch.cuda.is_available()),
        save_checkpoints=(not args.no_save_checkpoints),
    )

    ensure_dir(cfg.output_dir)

    print("\nConfiguration:")
    print(json.dumps(asdict(cfg), indent=2))

    final_results = []

    # Loop over models
    if cfg.model_name is not None:
        model_names = [cfg.model_name]
    else:
        model_names = MODEL_LIST

    for model_name in model_names:
        print(f"\n===== RUNNING MODEL: {model_name} =====")

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Loop over datasets
        for dataset_name in DATASETS:
            print(f"\n===== RUNNING DATASET: {dataset_name} =====")

            # You will need build_datasets_and_tokenizer to accept dataset_name
            # OR create a new dataset-loading function. For now, this assumes
            # build_datasets_and_tokenizer(cfg, dataset_name, tokenizer) exists.
            raw_train, raw_val, raw_em_eval = build_datasets_and_tokenizer(
                cfg=cfg,
                dataset_name=dataset_name,
            )

            train_ds = build_train_dataset(raw_train, tokenizer, cfg)
            val_ds = build_train_dataset(raw_val, tokenizer, cfg)
            em_eval_examples = build_em_eval_examples(raw_em_eval)

            for variant in args.variants:
                for seed in cfg.seeds:
                    g = torch.Generator()
                    g.manual_seed(seed)

                    train_loader = DataLoader(
                        train_ds,
                        batch_size=cfg.batch_size,
                        shuffle=True,
                        generator=g
                    )

                    val_loader = DataLoader(
                        val_ds,
                        batch_size=cfg.batch_size,
                        shuffle=False
                    )

                    result = run_single_experiment(
                        cfg=cfg,
                        model_name=model_name,
                        dataset_name=dataset_name,
                        variant=variant,
                        seed=seed,
                        tokenizer=tokenizer,
                        train_loader=train_loader,
                        val_loader=val_loader,
                        em_eval_examples=em_eval_examples,
                    )
                    final_results.append(result)

    print("\nDEBUG: Number of final results:", len(final_results))
    for r in final_results[:2]:
        print("Sample result keys:", r.keys())

    summary_rows = aggregate_final_results(final_results, cfg.output_dir)
    print_summary_table(summary_rows)
    print_reasoning_summary(summary_rows)

    with open(os.path.join(cfg.output_dir, "all_final_results.json"), "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2)

    print(f"\nAll results saved under: {cfg.output_dir}")


if __name__ == "__main__":
    main()