"""Training Pipeline for the PyTorch Intent Classifier.

Trains the LSTM/GRU model using CrossEntropyLoss and Adam optimizer.
Tracks training loss, validation loss, validation accuracy, and validation macro-F1.
Saves the best model checkpoint to 'models/classifier.pt'.
"""

from pathlib import Path
import sys
from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn as nn
from torch.optim import Adam

# Ensure project root is in path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from classifier.preprocessing import build_vocab, save_vocab
from classifier.dataset import get_dataloaders
from classifier.model import IntentClassifier


def evaluate_split(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float]:
    """Evaluates the model on a dataloader.

    Returns:
        loss, accuracy, macro_f1
    """
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["label"].to(device)

            logits = model(input_ids)
            loss = criterion(logits, labels)
            total_loss += loss.item() * len(labels)

            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_targets, all_preds)
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    return avg_loss, acc, macro_f1


def train_classifier(
    epochs: int = config.NUM_EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    learning_rate: float = config.LEARNING_RATE,
    rnn_type: str = config.RNN_TYPE,
) -> Path:
    """Trains the model and saves the best checkpoint based on validation macro-F1."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    # 1. Load training data to build vocabulary
    train_path = config.DATA_DIR / "train.csv"
    val_path = config.DATA_DIR / "val.csv"
    test_path = config.DATA_DIR / "test.csv"

    if not train_path.exists():
        raise FileNotFoundError(f"Training data not found at {train_path}. Run create_data.py first.")

    train_df = pd.read_csv(train_path)
    vocab = build_vocab(train_df["text"].tolist(), min_freq=1)
    vocab_size = len(vocab)
    save_vocab(vocab, config.MODELS_DIR / "vocab.json")
    print(f"Built and saved vocabulary: {vocab_size} tokens (no test set leakage).")

    # 2. Setup DataLoaders
    train_loader, val_loader, _ = get_dataloaders(
        train_path,
        val_path,
        test_path,
        vocab,
        config.INTENT2ID,
        batch_size=batch_size,
        max_len=config.MAX_SEQ_LEN,
    )

    # 3. Instantiate Model
    model = IntentClassifier(
        vocab_size=vocab_size,
        embedding_dim=config.EMBEDDING_DIM,
        hidden_dim=config.HIDDEN_DIM,
        num_classes=config.NUM_CLASSES,
        dropout=config.DROPOUT,
        rnn_type=rnn_type,
        bidirectional=config.BIDIRECTIONAL,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_val_f1 = 0.0
    best_checkpoint_path = config.MODEL_CHECKPOINT_PATH

    print("-" * 75)
    print(f"{'Epoch':<6} | {'Train Loss':<12} | {'Val Loss':<10} | {'Val Acc (%)':<12} | {'Val Macro-F1':<12} | {'Status'}")
    print("-" * 75)

    for epoch in range(1, epochs + 1):
        model.train()
        running_train_loss = 0.0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item() * len(labels)

        train_loss = running_train_loss / len(train_loader.dataset)
        val_loss, val_acc, val_f1 = evaluate_split(model, val_loader, criterion, device)
        scheduler.step(val_f1)

        status = ""
        # Checkpoint if validation macro-F1 improves
        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "vocab": vocab,
                "intent2id": config.INTENT2ID,
                "id2intent": config.ID2INTENT,
                "config": model.get_config(),
                "epoch": epoch,
                "best_val_f1": best_val_f1,
            }
            torch.save(checkpoint, best_checkpoint_path)
            status = f"* Saved Best Checkpoint (F1: {val_f1:.4f})"

        print(f"{epoch:<6} | {train_loss:<12.4f} | {val_loss:<10.4f} | {val_acc*100:<12.2f} | {val_f1:<12.4f} | {status}")

    print("-" * 75)
    print(f"Training complete. Best checkpoint saved to: {best_checkpoint_path}")
    return best_checkpoint_path


if __name__ == "__main__":
    train_classifier()
