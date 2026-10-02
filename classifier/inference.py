"""Inference module for the Intent Classifier.

Provides a clean `classify_text(text)` function that returns:
{
    "intent": "deadlines",
    "confidence": 0.94
}
"""

from pathlib import Path
import sys
from typing import Dict, Optional, Union
import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from classifier.preprocessing import text_to_indices
from classifier.model import IntentClassifier


class IntentPredictor:
    """Loads and caches the trained PyTorch model and vocabulary for fast inference."""

    def __init__(self, checkpoint_path: Union[str, Path] = config.MODEL_CHECKPOINT_PATH):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._load_checkpoint()

    def _load_checkpoint(self) -> None:
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found at {self.checkpoint_path}. Train the model first."
            )

        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self.vocab = checkpoint["vocab"]
        self.intent2id = checkpoint["intent2id"]
        self.id2intent = checkpoint["id2intent"]
        model_cfg = checkpoint["config"]

        self.model = IntentClassifier(
            vocab_size=model_cfg["vocab_size"],
            embedding_dim=model_cfg["embedding_dim"],
            hidden_dim=model_cfg["hidden_dim"],
            num_classes=model_cfg["num_classes"],
            dropout=model_cfg["dropout"],
            rnn_type=model_cfg["rnn_type"],
            bidirectional=model_cfg.get("bidirectional", False),
            padding_idx=model_cfg.get("padding_idx", 0),
        ).to(self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def predict(self, text: str) -> Dict[str, Union[str, float]]:
        """Predicts the intent and confidence for a given text string."""
        indices = text_to_indices(text, self.vocab, max_len=config.MAX_SEQ_LEN)
        input_tensor = torch.tensor([indices], dtype=torch.long, device=self.device)

        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=-1)[0]
            confidence, pred_idx = torch.max(probs, dim=-1)

        predicted_intent = self.id2intent[pred_idx.item()]
        confidence_val = round(confidence.item(), 4)

        return {
            "intent": predicted_intent,
            "confidence": confidence_val,
        }


# Global cached predictor instance for easy import across router and agents
_PREDICTOR_INSTANCE: Optional[IntentPredictor] = None


def classify_text(text: str) -> Dict[str, Union[str, float]]:
    """Clean inference function required by specification.

    Returns:
        {
            "intent": "deadlines",
            "confidence": 0.94
        }
    """
    global _PREDICTOR_INSTANCE
    if _PREDICTOR_INSTANCE is None:
        _PREDICTOR_INSTANCE = IntentPredictor()
    return _PREDICTOR_INSTANCE.predict(text)


if __name__ == "__main__":
    # Quick standalone test
    sample_queries = [
        "Why did I lose points on question 3 of the test?",
        "When is the final project due?",
        "I cannot log into the course website.",
        "Tell me about the course syllabus and topics.",
    ]
    for q in sample_queries:
        res = classify_text(q)
        print(f"Query: '{q}' -> Intent: {res['intent']} (Confidence: {res['confidence']:.2%})")

