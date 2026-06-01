import os
import re
import json
import torch
import argparse
import numpy as np

import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

# =========================
# ARGUMENTS
# =========================
parser = argparse.ArgumentParser()
parser.add_argument("--lambda_curv", type=float, default=0.0)
parser.add_argument("--experiment_name", type=str, default="baseline")
parser.add_argument("--epochs", type=int, default=2)
args = parser.parse_args()

# =========================
# SETUP
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SAVE_DIR = f"./experiments/{args.experiment_name}"
os.makedirs(SAVE_DIR, exist_ok=True)

# =========================
# LOAD DATA (GSM8K)
# =========================
dataset = load_dataset("gsm8k", "main")
train_data = dataset["train"].select(range(2000))  # subset for speed

# =========================
# TOKENIZER
# =========================
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

MAX_LEN = 128

def preprocess(example):
    text = example["question"] + "\nAnswer: " + example["answer"]

    tokens = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=MAX_LEN,
        return_tensors="pt"
    )

    return {
        "input_ids": tokens["input_ids"].squeeze(0),
        "attention_mask": tokens["attention_mask"].squeeze(0),
        "labels": tokens["input_ids"].squeeze(0)
    }

train_data = train_data.map(preprocess)
train_data.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

loader = DataLoader(train_data, batch_size=4, shuffle=True)

# =========================
# MODEL
# =========================
model = AutoModelForCausalLM.from_pretrained("gpt2").to(device)

# =========================
# CURVATURE FUNCTION
# =========================
def curvature_regularization(hidden_states, mask):
    v = hidden_states[:, 1:, :] - hidden_states[:, :-1, :]
    a = v[:, 1:, :] - v[:, :-1, :]

    valid_mask = mask[:, 2:]
    a_norm = torch.norm(a, dim=-1)

    loss = (a_norm * valid_mask).sum() / (valid_mask.sum() + 1e-8)
    return loss

# =========================
# LATENT DRIFT
# =========================
def latent_drift(hidden_states, mask):
    start = hidden_states[:, 0, :]
    end = hidden_states[:, -1, :]
    drift = torch.norm(end - start, dim=-1)
    return drift.mean()

# =========================
# OPTIMIZER
# =========================
optimizer = optim.AdamW(model.parameters(), lr=5e-5)

lambda_curv = args.lambda_curv

# =========================
# TRAINING LOOP
# =========================
logs = []

model.train()

for epoch in range(args.epochs):
    total_loss = 0
    total_curv = 0
    total_drift = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=True
        )

        task_loss = outputs.loss
        hidden_states = outputs.hidden_states[-1]

        curv_loss = curvature_regularization(hidden_states, attention_mask)
        drift = latent_drift(hidden_states, attention_mask)

        loss = task_loss + lambda_curv * curv_loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_curv += curv_loss.item()
        total_drift += drift.item()

    avg_loss = total_loss / len(loader)
    avg_curv = total_curv / len(loader)
    avg_drift = total_drift / len(loader)

    print(f"Epoch {epoch+1}")
    print(f"Loss: {avg_loss:.4f} | Curvature: {avg_curv:.4f} | Drift: {avg_drift:.4f}")

    logs.append({
        "epoch": epoch + 1,
        "loss": avg_loss,
        "curvature": avg_curv,
        "drift": avg_drift
    })

    # Save checkpoint
    torch.save(model.state_dict(), os.path.join(SAVE_DIR, f"model_epoch{epoch+1}.pt"))

# =========================
# SAVE LOGS
# =========================
with open(os.path.join(SAVE_DIR, "logs.json"), "w") as f:
    json.dump(logs, f, indent=4)

print(f"Experiment saved in {SAVE_DIR}")