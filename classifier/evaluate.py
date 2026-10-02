"""Evaluation Pipeline for the Intent Classifier.

Evaluates the best saved checkpoint ONLY on the unseen test set (data/test.csv).
Generates:
1. Accuracy
2. Macro-F1
3. Macro-Precision
4. Macro-Recall
5. Full Classification Report
6. Confusion Matrix plot saved to reports/confusion_matrix.png
"""

from pathlib import Path
import sys
from typing import Dict, Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from classifier.dataset import TextIntentDataset
from classifier.model import IntentClassifier


def evaluate_test_set(checkpoint_path: Path = config.MODEL_CHECKPOINT_PATH) -> Dict[str, Any]:
    """Runs rigorous evaluation on the unseen test split using the saved checkpoint."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}. Train the model first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # 1. Restore vocabulary and label maps
    vocab = checkpoint["vocab"]
    intent2id = checkpoint["intent2id"]
    id2intent = checkpoint["id2intent"]
    model_cfg = checkpoint["config"]

    # 2. Reconstruct model
    model = IntentClassifier(
        vocab_size=model_cfg["vocab_size"],
        embedding_dim=model_cfg["embedding_dim"],
        hidden_dim=model_cfg["hidden_dim"],
        num_classes=model_cfg["num_classes"],
        dropout=model_cfg["dropout"],
        rnn_type=model_cfg["rnn_type"],
        bidirectional=model_cfg.get("bidirectional", False),
        padding_idx=model_cfg.get("padding_idx", 0),
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 3. Load unseen test set
    test_path = config.DATA_DIR / "test.csv"
    if not test_path.exists():
        raise FileNotFoundError(f"Test split not found at {test_path}!")

    test_dataset = TextIntentDataset(
        data=test_path,
        vocab=vocab,
        intent2id=intent2id,
        max_len=config.MAX_SEQ_LEN,
    )
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    all_preds = []
    all_targets = []
    all_confs = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["label"].to(device)

            logits = model(input_ids)
            probs = torch.softmax(logits, dim=-1)
            confs, preds = torch.max(probs, dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())
            all_confs.extend(confs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    # 4. Calculate Metrics
    acc = accuracy_score(all_targets, all_preds)
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    macro_prec = precision_score(all_targets, all_preds, average="macro", zero_division=0)
    macro_rec = recall_score(all_targets, all_preds, average="macro", zero_division=0)

    target_names = [id2intent[i] for i in range(len(id2intent))]
    report = classification_report(all_targets, all_preds, target_names=target_names, digits=4)
    cm = confusion_matrix(all_targets, all_preds)

    print("=" * 65)
    print("GENUINE MODEL TEST SET EVALUATION RESULTS")
    print("=" * 65)
    print(f"Total Test Samples : {len(all_targets)}")
    print(f"Test Accuracy      : {acc * 100:.2f}%")
    print(f"Test Macro-F1      : {macro_f1:.4f}")
    print(f"Test Precision     : {macro_prec:.4f}")
    print(f"Test Recall        : {macro_rec:.4f}")
    print(f"Mean Confidence    : {np.mean(all_confs):.4f}")
    print("-" * 65)
    print("Classification Report:\n")
    print(report)
    print("-" * 65)
    print("Confusion Matrix:")
    print(cm)

    # 5. Save Confusion Matrix Plot
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
        cbar=True,
    )
    plt.title(f"Test Set Confusion Matrix (Acc: {acc*100:.1f}%, F1: {macro_f1:.3f})")
    plt.xlabel("Predicted Intent")
    plt.ylabel("True Intent")
    plt.tight_layout()
    plt.savefig(config.CONFUSION_MATRIX_PATH, dpi=300)
    plt.close()
    print(f"\n[OK] Confusion matrix plot saved to: {config.CONFUSION_MATRIX_PATH}")
    print("=" * 65)

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "precision": macro_prec,
        "recall": macro_rec,
        "report": report,
        "confusion_matrix": cm,
    }


if __name__ == "__main__":
    evaluate_test_set()
