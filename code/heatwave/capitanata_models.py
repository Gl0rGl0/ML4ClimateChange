"""Modelli e metriche condivisi dal benchmark omogeneo Capitanata."""
from __future__ import annotations

import copy
import math
import os
import random
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


DEEP_MODELS = {"lstm", "cnn", "bilstm_attention"}
MODEL_LABELS = {
    "logreg": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "svm_rbf": "SVM RBF",
    "lstm": "LSTM",
    "cnn": "1D-CNN",
    "bilstm_attention": "BiLSTM + Attention",
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def optimal_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if thresholds.size == 0:
        return 0.5, 0.0
    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        denom,
        out=np.zeros_like(denom),
        where=denom > 0,
    )
    best = int(np.nanargmax(f1))
    return float(thresholds[best]), float(f1[best])


def metric_values(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    climatology_scores: np.ndarray,
) -> dict[str, float]:
    predicted = scores >= threshold
    brier = brier_score_loss(y_true, scores)
    brier_reference = brier_score_loss(y_true, climatology_scores)
    return {
        "threshold": float(threshold),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores))
        if np.unique(y_true).size > 1 and np.unique(scores).size > 1
        else 0.5,
        "pr_auc": float(average_precision_score(y_true, scores)),
        "brier": float(brier),
        "brier_skill_score": float(1.0 - brier / brier_reference)
        if brier_reference > 0
        else float("nan"),
    }


def predict_sklearn_scores(model, X: np.ndarray, chunk_size: int = 200_000) -> np.ndarray:
    scores = np.empty(len(X), dtype=np.float32)
    for first in range(0, len(X), chunk_size):
        last = min(first + chunk_size, len(X))
        if hasattr(model, "predict_proba"):
            scores[first:last] = model.predict_proba(X[first:last])[:, 1]
        else:
            raw = model.decision_function(X[first:last])
            scores[first:last] = 1.0 / (1.0 + np.exp(-raw))
    return scores


if HAS_TORCH:

    class NumpySequenceDataset(Dataset):
        def __init__(self, X: np.ndarray, y: np.ndarray, look_back: int, n_features: int):
            self.X = X
            self.y = y
            self.look_back = look_back
            self.n_features = n_features

        def __len__(self) -> int:
            return len(self.y)

        def __getitem__(self, index: int):
            sequence = np.asarray(self.X[index]).reshape(self.look_back, self.n_features)
            return sequence, np.float32(self.y[index])


    def collate_sequences(batch):
        """Crea un solo buffer scrivibile per batch, anche da memmap read-only."""
        sequences, labels = zip(*batch)
        return torch.from_numpy(np.stack(sequences)), torch.from_numpy(np.asarray(labels))


    class LSTMClassifier(nn.Module):
        def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, dropout: float):
            super().__init__()
            self.lstm = nn.LSTM(
                input_dim,
                hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_dim, 16),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(16, 1),
            )

        def forward(self, x):
            output, _ = self.lstm(x)
            return self.head(output[:, -1]).squeeze(-1)


    class CNN1DClassifier(nn.Module):
        def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
            super().__init__()
            self.network = nn.Sequential(
                nn.Conv1d(input_dim, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv1d(32, hidden_dim, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_dim, 16),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(16, 1),
            )

        def forward(self, x):
            encoded = self.network(x.transpose(1, 2)).squeeze(-1)
            return self.head(encoded).squeeze(-1)


    class SelfAttention(nn.Module):
        def __init__(self, embed_dim: int):
            super().__init__()
            self.query = nn.Linear(embed_dim, embed_dim)
            self.key = nn.Linear(embed_dim, embed_dim)
            self.value = nn.Linear(embed_dim, embed_dim)
            self.scale = math.sqrt(embed_dim)

        def forward(self, x):
            weights = torch.softmax(
                torch.bmm(self.query(x), self.key(x).transpose(1, 2)) / self.scale,
                dim=-1,
            )
            return torch.bmm(weights, self.value(x))


    class BiLSTMAttentionClassifier(nn.Module):
        def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
            super().__init__()
            self.lstm = nn.LSTM(
                input_dim,
                hidden_dim,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=dropout,
            )
            self.attention = SelfAttention(hidden_dim * 2)
            self.head = nn.Sequential(
                nn.Linear(hidden_dim * 2, 32),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(32, 1),
            )

        def forward(self, x):
            encoded, _ = self.lstm(x)
            attended = self.attention(encoded).mean(dim=1)
            return self.head(attended).squeeze(-1)


def make_torch_model(model_name: str, input_dim: int, config: dict):
    if not HAS_TORCH:
        raise RuntimeError("PyTorch non disponibile")
    if model_name == "lstm":
        return LSTMClassifier(
            input_dim,
            int(config["hidden_dim"]),
            int(config["num_layers"]),
            float(config["dropout"]),
        )
    if model_name == "cnn":
        return CNN1DClassifier(input_dim, int(config["hidden_dim"]), float(config["dropout"]))
    if model_name == "bilstm_attention":
        return BiLSTMAttentionClassifier(
            input_dim, int(config["hidden_dim"]), float(config["dropout"])
        )
    raise ValueError(f"Modello deep sconosciuto: {model_name}")


def _sequence_loader(
    X: np.ndarray,
    y: np.ndarray,
    look_back: int,
    n_features: int,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
):
    dataset = NumpySequenceDataset(X, y, look_back, n_features)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        collate_fn=collate_sequences,
    )


def predict_torch_scores(
    model,
    X: np.ndarray,
    look_back: int,
    n_features: int,
    device,
    batch_size: int,
    num_workers: int,
) -> np.ndarray:
    placeholder = np.zeros(len(X), dtype=np.uint8)
    loader = _sequence_loader(
        X,
        placeholder,
        look_back,
        n_features,
        batch_size,
        False,
        num_workers,
        device.type == "cuda",
    )
    chunks = []
    model.eval()
    with torch.inference_mode():
        for batch_x, _ in loader:
            logits = model(batch_x.to(device, non_blocking=True).float())
            chunks.append(torch.sigmoid(logits).cpu().numpy().astype(np.float32))
    return np.concatenate(chunks)


def train_torch_model(
    model_name: str,
    config: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    look_back: int,
    n_features: int,
    max_epochs: int,
    patience: int,
    batch_size: int,
    inference_batch_size: int,
    num_workers: int,
    seed: int,
):
    if not HAS_TORCH:
        raise RuntimeError("PyTorch non disponibile")
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_torch_model(model_name, n_features, config).to(device)
    positives = float(y_train.sum())
    pos_weight = (len(y_train) - positives) / max(positives, 1.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]))
    loader = _sequence_loader(
        X_train,
        y_train,
        look_back,
        n_features,
        batch_size,
        True,
        num_workers,
        device.type == "cuda",
    )

    best_pr_auc = -np.inf
    best_state = None
    best_scores = None
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = torch.zeros((), device=device)
        n_seen = 0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True).float()
            batch_y = batch_y.to(device, non_blocking=True).float()
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(batch_y)
            n_seen += len(batch_y)
        validation_scores = predict_torch_scores(
            model,
            X_validation,
            look_back,
            n_features,
            device,
            inference_batch_size,
            num_workers,
        )
        validation_pr_auc = float(average_precision_score(y_validation, validation_scores))
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(total_loss.cpu()) / max(n_seen, 1),
                "validation_pr_auc": validation_pr_auc,
            }
        )
        print(
            f"      epoch {epoch:02d}: loss={history[-1]['train_loss']:.5f}, "
            f"validation PR-AUC={validation_pr_auc:.5f}",
            flush=True,
        )
        if validation_pr_auc > best_pr_auc + 1e-7:
            best_pr_auc = validation_pr_auc
            best_state = copy.deepcopy(model.state_dict())
            best_scores = validation_scores
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_state is None or best_scores is None:
        raise RuntimeError("Il training deep non ha prodotto uno stato valido")
    model.load_state_dict(best_state)
    return model, best_scores, best_epoch, history, device


def torch_artifact(model, model_name: str, config: dict, path: str | Path) -> None:
    if not HAS_TORCH:
        raise RuntimeError("PyTorch non disponibile")
    torch.save(
        {
            "model_name": model_name,
            "config": config,
            "state_dict": model.state_dict(),
        },
        path,
    )


def configure_torch_threads() -> None:
    if HAS_TORCH:
        cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
        torch.set_num_threads(max(1, cpus))
