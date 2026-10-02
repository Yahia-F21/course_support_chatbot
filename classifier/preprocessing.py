"""Text Preprocessing and Vocabulary Management.

Handles:
- Text cleaning and lowercasing
- Tokenization
- Building vocabulary ONLY from the training dataset (no data leakage)
- Mapping tokens to numerical IDs with <pad> (0) and <unk> (1)
- Padding and truncation to fixed sequence lengths
- Saving and loading vocabulary JSON files
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Union

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_IDX = 0
UNK_IDX = 1


def clean_text(text: str) -> str:
    """Normalizes input text: lowercases, strips whitespace, and removes unwanted characters."""
    if not isinstance(text, str):
        text = str(text)
    text = text.lower().strip()
    # Replace multiple spaces/newlines with single space
    text = re.sub(r"\s+", " ", text)
    return text


def tokenize(text: str) -> List[str]:
    """Tokenizes text into a list of word tokens using regex word-boundary matching."""
    cleaned = clean_text(text)
    # Extracts alphabetic and numeric words
    tokens = re.findall(r"\b[a-z0-9]+(?:'[a-z]+)?\b", cleaned)
    return tokens


def build_vocab(texts: List[str], min_freq: int = 1) -> Dict[str, int]:
    """Builds a vocabulary mapping (word -> int ID) strictly from training texts.

    <pad> is mapped to index 0.
    <unk> is mapped to index 1.
    All subsequent unique words meeting min_freq are mapped to 2, 3, 4, ...
    """
    word_counts: Dict[str, int] = {}
    for text in texts:
        for token in tokenize(text):
            word_counts[token] = word_counts.get(token, 0) + 1

    vocab: Dict[str, int] = {
        PAD_TOKEN: PAD_IDX,
        UNK_TOKEN: UNK_IDX,
    }

    current_idx = 2
    # Sort alphabetically for deterministic ordering
    for word in sorted(word_counts.keys()):
        if word_counts[word] >= min_freq:
            vocab[word] = current_idx
            current_idx += 1

    return vocab


def text_to_indices(text: str, vocab: Dict[str, int], max_len: int = 32) -> List[int]:
    """Converts a string of text into a fixed-length list of integer token IDs.

    Tokens not found in vocab are replaced with UNK_IDX.
    Sequences shorter than max_len are padded with PAD_IDX.
    Sequences longer than max_len are truncated.
    """
    tokens = tokenize(text)
    indices = [vocab.get(token, UNK_IDX) for token in tokens]

    # Truncate if longer than max_len
    if len(indices) > max_len:
        indices = indices[:max_len]
    else:
        # Pad with PAD_IDX
        indices = indices + [PAD_IDX] * (max_len - len(indices))

    return indices


def save_vocab(vocab: Dict[str, int], file_path: Union[str, Path]) -> None:
    """Saves the vocabulary dictionary to a JSON file."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2)


def load_vocab(file_path: Union[str, Path]) -> Dict[str, int]:
    """Loads a saved vocabulary JSON file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Vocabulary file not found at {path}")
    with open(path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    return vocab

