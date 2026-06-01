import math
import random
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM


@dataclass
class Config:
    model_name: str = "gpt2"
    max_len: int = 128
    batch_size: int = 4
    lr: float = 5e-5
    epochs: int = 3
    train_subset: int = 2000
    val_subset: int = 300

    lambda_traj: float = 0.05      # K(gamma)
    lambda_dir: float = 0.02       # kappa_t
    lambda_metric: float = 0.01    # C_t surrogate

    use_cap: bool = False
    tau: float = 0.5
    cap_alpha: float = 0.2

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_dataloaders(cfg: Config):
    dataset = load_dataset("gsm8k", "main")

    train_data = dataset["train"].select(range(cfg.train_subset))
    val_data = dataset["test"].select(range(cfg.val_subset))

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    def preprocess(example):
        text = example["question"] + "\nAnswer: " + example["answer"]
        tokens = tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=cfg.max_len,
            return_tensors="pt"
        )
        input_ids = tokens["input_ids"].squeeze(0)
        attention_mask = tokens["attention_mask"].squeeze(0)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": input_ids.clone(),
        }

    train_data = train_data.map(preprocess)
    val_data = val_data.map(preprocess)

    cols = ["input_ids", "attention_mask", "labels"]
    train_data.set_format(type="torch", columns=cols)
    val_data.set_format(type="torch", columns=cols)

    train_loader = DataLoader(train_data, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=cfg.batch_size, shuffle=False)

    return tokenizer, train_loader, val_loader


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    x = x * mask
    return x.sum() / (mask.sum() + 1e-8)


def trajectory_curvature_loss(hidden_states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # hidden_states: (B, T, D), mask: (B, T)
    v = hidden_states[:, 1:, :] - hidden_states[:, :-1, :]
    a = v[:, 1:, :] - v[:, :-1, :]
    valid_mask = mask[:, 2:].float()
    a_norm_sq = (a ** 2).sum(dim=-1)
    return masked_mean(a_norm_sq, valid_mask)


def directional_curvature_loss(hidden_states: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    u = hidden_states[:, 1:-1, :] - hidden_states[:, :-2, :]
    v = hidden_states[:, 2:, :] - hidden_states[:, 1:-1, :]

    num = ((v - u) ** 2).sum(dim=-1)
    denom = (u.norm(dim=-1) ** 2) * (v.norm(dim=-1) ** 2) + eps

    kappa = num / denom
    valid_mask = mask[:, 2:].float()
    return masked_mean(kappa, valid_mask)


def metric_smoothness_surrogate(hidden_states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # Practical surrogate for Jacobian variation
    # Penalizes instability of local latent transitions
    delta = hidden_states[:, 2:, :] - 2 * hidden_states[:, 1:-1, :] + hidden_states[:, :-2, :]
    valid_mask = mask[:, 2:].float()
    delta_norm_sq = (delta ** 2).sum(dim=-1)
    return masked_mean(delta_norm_sq, valid_mask)


@torch.no_grad()
def compute_drift_metrics(hidden_states: torch.Tensor, mask: torch.Tensor) -> Dict[str, float]:
    v = hidden_states[:, 1:, :] - hidden_states[:, :-1, :]
    a = v[:, 1:, :] - v[:, :-1, :]
    valid_mask = mask[:, 2:].float()

    drift = ((a ** 2).sum(dim=-1).sqrt() * valid_mask).sum() / (valid_mask.sum() + 1e-8)

    u = hidden_states[:, 1:-1, :] - hidden_states[:, :-2, :]
    v2 = hidden_states[:, 2:, :] - hidden_states[:, 1:-1, :]
    num = ((v2 - u) ** 2).sum(dim=-1)
    denom = (u.norm(dim=-1) ** 2) * (v2.norm(dim=-1) ** 2) + 1e-8
    kappa = (num * valid_mask).sum() / (valid_mask.sum() + 1e-8)

    return {
        "mean_drift": drift.item(),
        "mean_kappa": kappa.item(),
    }


def maybe_apply_cap(hidden_states: torch.Tensor, mask: torch.Tensor, tau: float, alpha: float) -> torch.Tensor:
    """
    Practical CAP:
    If local curvature is too high, pull the current state toward the previous state.
    """
    h = hidden_states.clone()
    u = h[:, 1:-1, :] - h[:, :-2, :]
    v = h[:, 2:, :] - h[:, 1:-1, :]
    num = ((v - u) ** 2).sum(dim=-1)
    denom = (u.norm(dim=-1) ** 2) * (v.norm(dim=-1) ** 2) + 1e-8
    kappa = num / denom

    unstable = (kappa > tau).unsqueeze(-1)  # (B, T-2, 1)
    corrected = (1.0 - alpha) * h[:, 2:, :] + alpha * h[:, 1:-1, :]
    h[:, 2:, :] = torch.where(unstable, corrected, h[:, 2:, :])
    return h


def train_one_epoch(model, loader, optimizer, cfg: Config):
    model.train()
    total = {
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

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=True,
            return_dict=True,
        )

        task_loss = outputs.loss
        hidden_states = outputs.hidden_states[-1]  # (B, T, D)

        traj_loss = trajectory_curvature_loss(hidden_states, attention_mask)
        dir_loss = directional_curvature_loss(hidden_states, attention_mask)
        metric_loss = metric_smoothness_surrogate(hidden_states, attention_mask)

        loss = (
            task_loss
            + cfg.lambda_traj * traj_loss
            + cfg.lambda_dir * dir_loss
            + cfg.lambda_metric * metric_loss
        )

        loss.backward()
        optimizer.step()

        total["loss"] += loss.item()
        total["task_loss"] += task_loss.item()
        total["traj_loss"] += traj_loss.item()
        total["dir_loss"] += dir_loss.item()
        total["metric_loss"] += metric_loss.item()

    n = len(loader)
    return {k: v / n for k, v in total.items()}


@torch.no_grad()
def evaluate(model, loader, cfg: Config):
    model.eval()

    total_loss = 0.0
    total_drift = 0.0
    total_kappa = 0.0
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

        if cfg.use_cap:
            hidden_states = maybe_apply_cap(hidden_states, attention_mask, cfg.tau, cfg.cap_alpha)

        metrics = compute_drift_metrics(hidden_states, attention_mask)

        total_loss += outputs.loss.item()
        total_drift += metrics["mean_drift"]
        total_kappa += metrics["mean_kappa"]
        n += 1

    ppl = math.exp(total_loss / n) if total_loss / n < 20 else float("inf")

    return {
        "val_loss": total_loss / n,
        "perplexity": ppl,
        "mean_drift": total_drift / n,
        "mean_kappa": total_kappa / n,
    }


def main():
    cfg = Config()
    set_seed(cfg.seed)

    tokenizer, train_loader, val_loader = build_dataloaders(cfg)

    model = AutoModelForCausalLM.from_pretrained(cfg.model_name).to(cfg.device)
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr)

    best_val = float("inf")

    for epoch in range(cfg.epochs):
        train_stats = train_one_epoch(model, train_loader, optimizer, cfg)
        val_stats = evaluate(model, val_loader, cfg)

        print(f"\nEpoch {epoch + 1}")
        print("Train:", train_stats)
        print("Val  :", val_stats)

        if val_stats["val_loss"] < best_val:
            best_val = val_stats["val_loss"]
            torch.save(model.state_dict(), "best_curvature_model.pt")


if __name__ == "__main__":
    main()