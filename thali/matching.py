"""Stage 2 - Matching: encode each food crop, then kNN against labelled dish prototypes.

FeatureEncoder provides the DINOv2 baseline. The optional colour/texture mode uses
ColourTextureEncoder in ct_recognition.py with the same embedding interface,
plus direct predictions from its jointly trained classification head.
"""
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class FeatureEncoder:
    def __init__(self, model_id: str, device: str):
        from transformers import AutoImageProcessor, AutoModel

        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(device).eval()

    @torch.inference_mode()
    def __call__(self, images: list[Image.Image], batch_size: int = 16) -> np.ndarray:
        feats = []
        for i in range(0, len(images), batch_size):
            inputs = self.processor(images=images[i : i + batch_size], return_tensors="pt").to(self.device)
            feats.append(F.normalize(self.model(**inputs).pooler_output, dim=-1).float().cpu())
        return torch.cat(feats).numpy() if feats else np.zeros((0, 0), dtype=np.float32)


class PrototypeKNN:
    def __init__(self, embeddings: np.ndarray, labels: list[str], k: int = 5, min_similarity: float = 0.35):
        self.embeddings = embeddings
        self.labels = labels
        self.k = k
        self.min_similarity = min_similarity

    @classmethod
    def load(cls, path: Path, **kwargs):
        if not Path(path).exists():
            return None
        data = np.load(path)
        return cls(data["embeddings"], data["labels"].tolist(), **kwargs)

    def save(self, path: Path):
        np.savez(path, embeddings=self.embeddings, labels=np.array(self.labels))

    def predict(self, feats: np.ndarray) -> list[tuple[str, float]]:
        """Similarity-weighted vote over the k nearest prototypes. Returns (label, confidence)."""
        sims = feats @ self.embeddings.T
        preds = []
        for row in sims:
            top = np.argsort(row)[::-1][: self.k]
            if row[top[0]] < self.min_similarity:
                preds.append(("unknown", float(row[top[0]])))
                continue
            votes = defaultdict(float)
            for j in top:
                votes[self.labels[j]] += max(row[j], 0.0)
            label = max(votes, key=votes.get)
            preds.append((label, votes[label] / sum(votes.values())))
        return preds


class LinearEmbeddingClassifier:
    """Softmax head over frozen embeddings.

    Predictions whose top probability is below ``min_confidence`` are reported as
    "unknown" (with the probability kept), so dishes outside the trained classes are
    not given another dish's calories. 0.5 was selected on WED development plates
    (tune_rejection.py, 20 December 2026); 0 disables rejection.
    """

    def __init__(self, weights: np.ndarray, bias: np.ndarray, labels: list[str], min_confidence: float = 0.0):
        if weights.ndim != 2 or bias.shape != (weights.shape[0],) or len(labels) != weights.shape[0]:
            raise ValueError("Classifier weights, bias, and labels have incompatible shapes.")
        if not np.isfinite(weights).all() or not np.isfinite(bias).all():
            raise ValueError("Classifier parameters must be finite.")
        if not 0.0 <= min_confidence < 1.0:
            raise ValueError("min_confidence must be in [0, 1).")
        self.min_confidence = float(min_confidence)
        self.weights = weights.astype(np.float32, copy=False)
        self.bias = bias.astype(np.float32, copy=False)
        self.labels = labels

    @classmethod
    def load(cls, path: Path, min_confidence: float = 0.0):
        data = np.load(path, allow_pickle=False)
        return cls(data["weights"], data["bias"], data["labels"].tolist(), min_confidence)

    def predict(self, feats: np.ndarray) -> list[tuple[str, float]]:
        if feats.ndim != 2 or feats.shape[1] != self.weights.shape[1]:
            raise ValueError("Feature dimensions do not match the trained classifier.")
        logits = feats @ self.weights.T + self.bias
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        indices = probabilities.argmax(axis=1)
        return [(self.labels[i] if probabilities[row, i] >= self.min_confidence else "unknown",
                 float(probabilities[row, i])) for row, i in enumerate(indices)]
