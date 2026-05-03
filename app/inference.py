from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import torch

from app.model import CharCNNUrlClassifier
from app.preprocessing import encode_url


@dataclass
class PredictionResult:
    label: str
    confidence: float
    probabilities: Dict[str, float]


class URLClassifierService:
    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        self.device = torch.device("cpu")
        checkpoint = torch.load(self.model_path, map_location=self.device)
        self.label2id: Dict[str, int] = checkpoint["label2id"]
        raw_id2label = checkpoint["id2label"]
        self.id2label = {int(k): v for k, v in raw_id2label.items()}
        self.stoi = checkpoint["stoi"]
        self.max_len = checkpoint["max_len"]
        self.pad_idx = checkpoint["pad_idx"]
        self.unk_idx = checkpoint["unk_idx"]
        hparams = checkpoint["model_hparams"]

        self.model = CharCNNUrlClassifier(
            vocab_size=hparams["vocab_size"],
            embed_dim=hparams["embed_dim"],
            channels=hparams["channels"],
            hidden_dim=hparams["hidden_dim"],
            num_classes=hparams["num_classes"],
            pad_idx=self.pad_idx,
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def predict(self, url: str) -> PredictionResult:
        from app.preprocessing import normalize_host

        host_text = normalize_host(url, max_len=self.max_len)

        token_ids = encode_url(
            url=host_text,
            stoi=self.stoi,
            max_len=self.max_len,
            pad_idx=self.pad_idx,
            unk_idx=self.unk_idx,
        )

        inputs = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits = self.model(inputs)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

        predicted_idx = int(probs.argmax())
        probabilities = {self.id2label[i]: float(probs[i]) for i in range(len(probs))}

        return PredictionResult(
            label=self.id2label[predicted_idx],
            confidence=float(probs[predicted_idx]),
            probabilities=probabilities,
        )
