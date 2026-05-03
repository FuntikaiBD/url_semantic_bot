from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset

from app.model import CharCNNUrlClassifier
from app.preprocessing import DEFAULT_MAX_LEN, DEFAULT_PAD_IDX, DEFAULT_UNK_IDX, build_default_vocab, normalize_url


class UrlDataset(Dataset):
    def __init__(
        self,
        urls: list[str],
        labels: np.ndarray,
        stoi: dict[str, int],
        max_len: int,
        pad_idx: int = DEFAULT_PAD_IDX,
        unk_idx: int = DEFAULT_UNK_IDX,
    ) -> None:
        self.urls = urls
        self.labels = labels
        self.stoi = stoi
        self.max_len = max_len
        self.pad_idx = pad_idx
        self.unk_idx = unk_idx

    def __len__(self) -> int:
        return len(self.urls)

    def _encode(self, url: str) -> torch.Tensor:
        normalized = normalize_url(url, max_len=self.max_len)
        arr = np.full(self.max_len, self.pad_idx, dtype=np.int64)
        for i, char in enumerate(normalized):
            arr[i] = self.stoi.get(char, self.unk_idx)
        return torch.tensor(arr, dtype=torch.long)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._encode(self.urls[idx]), torch.tensor(int(self.labels[idx]), dtype=torch.long)


def prepare_dataframe(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    from app.preprocessing import normalize_host

    clean = df.dropna(subset=["url", "type"]).copy()
    clean["url"] = clean["url"].astype(str).str.strip()
    clean["type"] = clean["type"].astype(str).str.strip()

    clean["host"] = clean["url"].map(normalize_host)
    clean = clean[clean["host"] != ""].copy()

    host_label_counts = (
        clean.groupby(["host", "type"])
        .size()
        .unstack(fill_value=0)
    )

    host_label_counts["total"] = host_label_counts.sum(axis=1)
    host_label_counts["dominant_label"] = host_label_counts.idxmax(axis=1)
    host_label_counts["dominant_count"] = host_label_counts.drop(columns=["total", "dominant_label"]).max(axis=1)
    host_label_counts["dominant_share"] = host_label_counts["dominant_count"] / host_label_counts["total"]

    stable_hosts = host_label_counts[
        (host_label_counts["total"] >= 3) &
        (host_label_counts["dominant_share"] >= 0.90)
    ].copy()

    result = stable_hosts.reset_index()[["host", "dominant_label"]].rename(
        columns={"host": "url", "dominant_label": "type"}
    )

    result = result.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return result


def build_loaders(
    df: pd.DataFrame,
    stoi: dict[str, int],
    max_len: int,
    batch_size: int,
    seed: int,
) -> tuple[DataLoader, DataLoader, DataLoader, dict[str, int], dict[int, str], np.ndarray]:
    labels = sorted(df["type"].unique())
    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for label, i in label2id.items()}

    urls = df["url"].tolist()
    y = np.array([label2id[label] for label in df["type"]], dtype=np.int64)

    urls_train, urls_temp, y_train, y_temp = train_test_split(
        urls,
        y,
        test_size=0.2,
        random_state=seed,
        stratify=y,
    )
    urls_val, urls_test, y_val, y_test = train_test_split(
        urls_temp,
        y_temp,
        test_size=0.5,
        random_state=seed,
        stratify=y_temp,
    )

    train_loader = DataLoader(
        UrlDataset(urls_train, y_train, stoi=stoi, max_len=max_len),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        UrlDataset(urls_val, y_val, stoi=stoi, max_len=max_len),
        batch_size=max(batch_size * 2, 512),
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        UrlDataset(urls_test, y_test, stoi=stoi, max_len=max_len),
        batch_size=max(batch_size * 2, 512),
        shuffle=False,
        num_workers=0,
    )

    train_class_counts = np.bincount(y_train, minlength=len(labels))
    return train_loader, val_loader, test_loader, label2id, id2label, train_class_counts


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> dict[str, object]:
    model.eval()
    losses: list[float] = []
    ys: list[int] = []
    ps: list[int] = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            preds = logits.argmax(dim=1)

            losses.append(float(loss.item()))
            ys.extend(yb.cpu().tolist())
            ps.extend(preds.cpu().tolist())

    ys_np = np.array(ys)
    ps_np = np.array(ps)
    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "accuracy": float(accuracy_score(ys_np, ps_np)),
        "macro_f1": float(f1_score(ys_np, ps_np, average="macro")),
        "ys": ys_np,
        "ps": ps_np,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Обучение модели классификации URL")
    parser.add_argument("--dataset", required=True, help="Путь к malicious_phish.csv или archive.zip")
    parser.add_argument("--output-dir", default="models", help="Куда сохранить модель и метрики")
    parser.add_argument("--epochs", type=int, default=10, help="Количество эпох")
    parser.add_argument("--batch-size", type=int, default=512, help="Размер батча")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--max-benign",
        type=int,
        default=0,
        help="Если > 0, ограничить только benign этим числом. 0 = не ограничивать",
    )
    args = parser.parse_args()

    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(args.dataset, compression="infer", usecols=["url", "type"])
    df = prepare_dataframe(raw_df, seed=args.seed)

    if args.max_benign > 0:
        benign_df = df[df["type"] == "benign"].sample(n=min(args.max_benign, (df["type"] == "benign").sum()), random_state=args.seed)
        other_df = df[df["type"] != "benign"]
        df = pd.concat([benign_df, other_df], ignore_index=True).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    stoi = build_default_vocab()
    max_len = DEFAULT_MAX_LEN

    train_loader, val_loader, test_loader, label2id, id2label, train_class_counts = build_loaders(
        df=df,
        stoi=stoi,
        max_len=max_len,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    device = torch.device("cpu")
    model = CharCNNUrlClassifier(
        vocab_size=len(stoi) + 2,
        embed_dim=48,
        channels=128,
        hidden_dim=128,
        num_classes=len(label2id),
        pad_idx=DEFAULT_PAD_IDX,
    ).to(device)

    class_weights = train_class_counts.sum() / (len(train_class_counts) * np.maximum(train_class_counts, 1))
    class_weights_t = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_t, label_smoothing=0.03)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1,
    )

    history: list[dict[str, float]] = []
    best_val_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    patience = 3
    bad_epochs = 0

    for epoch in range(args.epochs):
        model.train()
        train_losses: list[float] = []

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(float(loss.item()))

        val_metrics = evaluate(model, val_loader, criterion=criterion, device=device)
        scheduler.step(val_metrics["macro_f1"])

        epoch_row = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(train_losses)) if train_losses else 0.0,
            "val_loss": float(val_metrics["loss"]),
            "val_accuracy": float(val_metrics["accuracy"]),
            "val_macro_f1": float(val_metrics["macro_f1"]),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(epoch_row)
        print(epoch_row)

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = float(val_metrics["macro_f1"])
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch + 1
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping on epoch {epoch + 1}")
                break

    if best_state is None:
        raise RuntimeError("Не удалось получить best_state во время обучения")

    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, criterion=criterion, device=device)
    ys = test_metrics["ys"]
    ps = test_metrics["ps"]

    metrics = {
        "dataset_path": args.dataset,
        "num_rows_after_cleaning": int(len(df)),
        "best_epoch": int(best_epoch),
        "labels": [id2label[i] for i in range(len(id2label))],
        "history": history,
        "final_test_accuracy": float(test_metrics["accuracy"]),
        "final_test_macro_f1": float(test_metrics["macro_f1"]),
        "classification_report": classification_report(
            ys,
            ps,
            target_names=[id2label[i] for i in range(len(id2label))],
            output_dict=True,
        ),
        "confusion_matrix": confusion_matrix(ys, ps).tolist(),
    }

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "label2id": label2id,
        "id2label": {str(k): v for k, v in id2label.items()},
        "stoi": stoi,
        "max_len": max_len,
        "pad_idx": DEFAULT_PAD_IDX,
        "unk_idx": DEFAULT_UNK_IDX,
        "model_hparams": {
            "vocab_size": len(stoi) + 2,
            "embed_dim": 48,
            "channels": 128,
            "hidden_dim": 128,
            "num_classes": len(label2id),
        },
    }

    torch.save(checkpoint, output_dir / "url_semantic_cnn.pt")
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("\nГотово.")
    print(f"Модель: {output_dir / 'url_semantic_cnn.pt'}")
    print(f"Метрики: {output_dir / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
