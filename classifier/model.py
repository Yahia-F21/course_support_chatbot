"""PyTorch Implementation of the Intent Classifier Neural Network.

Architecture:
    Input Token IDs
          ↓
    Embedding Layer (vocab_size -> embedding_dim, with padding_idx=0)
          ↓
    Recurrent Layer (GRU or LSTM)
          ↓
    Final Hidden State
          ↓
    Dropout Regularization
          ↓
    Linear Classification Layer (hidden_dim -> num_classes)
          ↓
    Class Logits (4 classes: grading, deadlines, technical, general)
"""

from typing import Dict, Any
import torch
import torch.nn as nn


class IntentClassifier(nn.Module):
    """Deep learning intent classifier using an Embedding layer, GRU/LSTM, and a linear head."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 100,
        hidden_dim: int = 128,
        num_classes: int = 4,
        dropout: float = 0.3,
        rnn_type: str = "GRU",
        bidirectional: bool = False,
        padding_idx: int = 0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.dropout_rate = dropout
        self.rnn_type = rnn_type.upper()
        self.bidirectional = bidirectional
        self.padding_idx = padding_idx

        # 1. Embedding Layer: maps token IDs to dense vectors
        # padding_idx=0 ensures <pad> vectors remain zeros and are not updated by gradient descent
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx,
        )

        # 2. Recurrent Sequential Layer: captures sequential context across words
        if self.rnn_type == "GRU":
            self.rnn = nn.GRU(
                input_size=embedding_dim,
                hidden_size=hidden_dim,
                batch_first=True,
                bidirectional=bidirectional,
            )
        elif self.rnn_type == "LSTM":
            self.rnn = nn.LSTM(
                input_size=embedding_dim,
                hidden_size=hidden_dim,
                batch_first=True,
                bidirectional=bidirectional,
            )
        else:
            raise ValueError(f"Unsupported rnn_type: '{rnn_type}'. Must be 'GRU' or 'LSTM'.")

        # 3. Dropout Layer: prevents overfitting by randomly zeroing activations
        self.dropout = nn.Dropout(p=dropout)

        # 4. Linear Layer: projects final hidden state representation to intent classes
        fc_input_dim = hidden_dim * 2 if bidirectional else hidden_dim
        self.fc = nn.Linear(fc_input_dim, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            input_ids: LongTensor of shape [batch_size, seq_len]

        Returns:
            logits: FloatTensor of shape [batch_size, num_classes] (raw unnormalized scores)
        """
        # [batch_size, seq_len] -> [batch_size, seq_len, embedding_dim]
        embedded = self.embedding(input_ids)

        if self.rnn_type == "GRU":
            # out: [batch_size, seq_len, hidden_dim (* 2 if bidirectional)]
            # hidden: [num_layers * num_directions, batch_size, hidden_dim]
            out, hidden = self.rnn(embedded)
        else:  # LSTM
            # hidden is a tuple of (h_n, c_n)
            out, (hidden, cell) = self.rnn(embedded)

        # Extract the true final hidden state corresponding to the last non-padding token
        lengths = (input_ids != self.padding_idx).sum(dim=1).clamp(min=1)  # [batch_size]
        batch_size = input_ids.size(0)

        if self.bidirectional:
            # out shape: [batch_size, seq_len, hidden_dim * 2]
            # Forward direction is [:hidden_dim], backward direction is [hidden_dim:]
            forward_out = out[:, :, :self.hidden_dim]
            backward_out = out[:, :, self.hidden_dim:]
            
            # Forward last valid token:
            last_forward = forward_out[torch.arange(batch_size, device=input_ids.device), lengths - 1]
            # Backward first token (has read the entire sequence backwards):
            first_backward = backward_out[:, 0, :]
            final_hidden = torch.cat((last_forward, first_backward), dim=1)
        else:
            # Unidirectional: select output at the last non-pad word index
            final_hidden = out[torch.arange(batch_size, device=input_ids.device), lengths - 1]

        # Apply dropout regularization
        dropped = self.dropout(final_hidden)

        # Compute output logits: [batch_size, num_classes]
        logits = self.fc(dropped)
        return logits

    def get_config(self) -> Dict[str, Any]:
        """Returns the model configuration dictionary for serialization/saving."""
        return {
            "vocab_size": self.vocab_size,
            "embedding_dim": self.embedding_dim,
            "hidden_dim": self.hidden_dim,
            "num_classes": self.num_classes,
            "dropout": self.dropout_rate,
            "rnn_type": self.rnn_type,
            "bidirectional": self.bidirectional,
            "padding_idx": self.padding_idx,
        }
