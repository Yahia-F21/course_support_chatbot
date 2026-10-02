"""PyTorch Dataset and DataLoader implementation for Intent Classification.

Reads CSV splits, applies tokenization and vocabulary numericalization,
and wraps data in torch.utils.data.DataLoader with batching and shuffling.
"""

from pathlib import Path
from typing import Dict, List, Tuple, Union
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from classifier.preprocessing import text_to_indices


class TextIntentDataset(Dataset):
    """Custom PyTorch Dataset for intent classification."""

    def __init__(
        self,
        data: Union[pd.DataFrame, str, Path],
        vocab: Dict[str, int],
        intent2id: Dict[str, int],
        max_len: int = 32,
    ):
        if isinstance(data, (str, Path)):
            self.df = pd.read_csv(data)
        elif isinstance(data, pd.DataFrame):
            self.df = data.copy()
        else:
            raise TypeError("Data must be a DataFrame or path to a CSV file.")

        self.vocab = vocab
        self.intent2id = intent2id
        self.max_len = max_len

        # Extract texts and labels
        self.texts: List[str] = self.df["text"].astype(str).tolist()
        self.labels: List[int] = [self.intent2id[intent] for intent in self.df["intent"]]

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        raw_text = self.texts[idx]
        label_id = self.labels[idx]

        # Convert text to padded numerical token IDs
        indices = text_to_indices(raw_text, self.vocab, self.max_len)

        return {
            "input_ids": torch.tensor(indices, dtype=torch.long),
            "label": torch.tensor(label_id, dtype=torch.long),
            "raw_text": raw_text,
        }


def get_dataloaders(
    train_path: Union[str, Path],
    val_path: Union[str, Path],
    test_path: Union[str, Path],
    vocab: Dict[str, int],
    intent2id: Dict[str, int],
    batch_size: int = 16,
    max_len: int = 32,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Instantiates PyTorch DataLoaders for train, validation, and test sets.

    Train loader is shuffled; val and test loaders are sequential.
    """
    train_dataset = TextIntentDataset(train_path, vocab, intent2id, max_len=max_len)
    val_dataset = TextIntentDataset(val_path, vocab, intent2id, max_len=max_len)
    test_dataset = TextIntentDataset(test_path, vocab, intent2id, max_len=max_len)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader

