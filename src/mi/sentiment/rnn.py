"""RNN sentiment classifier. Owner: Nada.

Part of the course requirement to use all of RNN, LSTM, GRU, HMM and
Transformer (see CONTRACT.md section 1). All sentiment models use the same
data, so the report can compare them on the same test set.

Input : data/processed/train.csv, test.csv (column review_clean -> sentiment_label,
        labels from mi.common.schemas.SENTIMENT_LABELS)
Model : embedding -> plain RNN (nn.RNN, tanh) -> mean of the hidden states over the
        real (non-padding) tokens -> dropout -> linear layer over 3 classes
        - the vocabulary is built from TRAIN only
        - a validation split is held out from TRAIN (never test) for early stopping
        - class weights in the loss (neutral is only ~9% of reviews)
        - gradient clipping, because plain RNNs are prone to exploding gradients
Output: models/sentiment_rnn.pt (git-ignored)
        results/metrics_sentiment_rnn.json  (via mi.common.evaluation.evaluate,
        module="sentiment", model="rnn", on the FULL test set)
        reports/figures/cm_sentiment_rnn.png
Run   : python -m mi.sentiment.rnn                  (full run; use a GPU, e.g. Colab)
        python -m mi.sentiment.rnn --subset 5000    (quick check on a laptop)
Tests : tests/test_sentiment_rnn.py
Note  : own code; it does not import the other sentiment files.

Why mean-pooling: a plain RNN's last hidden state mostly remembers the end of
the review (vanishing gradients). Averaging all hidden states lets words from
the whole review reach the classifier.
"""
import argparse
import re
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch import nn

from mi.common.config import load_config, path
from mi.common.schemas import SENTIMENT_LABELS

PAD, UNK = "<pad>", "<unk>"
MAX_LEN = 200  # the 95th percentile of review length is ~180 words
LABEL_TO_ID = {label: i for i, label in enumerate(SENTIMENT_LABELS)}


# ---------------------------------------------------------------- text -> ids
_TOKEN = re.compile(r"[a-z0-9']+|[!?]")


def tokenize(text) -> list[str]:
    """Words, plus "!" and "?" as their own tokens (they carry feeling); other punctuation
    is dropped, so "great!" and "great." both give "great". Lower-cases first, so it works
    on review_clean and on raw text typed into the dashboard."""
    return _TOKEN.findall(text.lower()) if isinstance(text, str) else []


def build_vocab(texts, min_freq: int = 2, max_size: int = 30_000) -> dict[str, int]:
    """Word -> id. Id 0 is padding, id 1 is unknown. Most frequent words first."""
    counts: dict[str, int] = {}
    for text in texts:
        for word in tokenize(text):
            counts[word] = counts.get(word, 0) + 1
    frequent = [w for w, c in counts.items() if c >= min_freq]
    frequent.sort(key=lambda w: (-counts[w], w))  # ties broken alphabetically -> reproducible
    vocab = {PAD: 0, UNK: 1}
    for word in frequent[: max(0, max_size - 2)]:
        vocab[word] = len(vocab)
    return vocab


def texts_to_tensor(texts, vocab: dict[str, int], max_len: int = MAX_LEN) -> torch.Tensor:
    """(n_texts, max_len) tensor of word ids, cut to max_len and right-padded with 0."""
    unk = vocab[UNK]
    out = torch.zeros((len(texts), max_len), dtype=torch.long)
    for row, text in enumerate(texts):
        ids = [vocab.get(w, unk) for w in tokenize(text)[:max_len]] or [unk]  # empty -> one <unk>
        out[row, : len(ids)] = torch.tensor(ids)
    return out


# ---------------------------------------------------------------------- model
class RNNClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_dim: int = 128,
                 n_classes: int = len(SENTIMENT_LABELS), dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True, nonlinearity="tanh")
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, n_classes)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        mask = (ids != 0).unsqueeze(-1).float()           # (batch, seq, 1): 1 for real words
        states, _ = self.rnn(self.embedding(ids))         # (batch, seq, hidden)
        pooled = (states * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        return self.out(self.dropout(pooled))             # logits (batch, n_classes)


# ------------------------------------------------------------------- training
def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def class_weights(y: np.ndarray, n_classes: int) -> torch.Tensor:
    """Inverse class frequency, scaled so the average weight is 1."""
    counts = np.bincount(y, minlength=n_classes).astype(float)
    weights = counts.sum() / (n_classes * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float)


@torch.no_grad()
def _probabilities(model: RNNClassifier, x: torch.Tensor, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    parts = [torch.softmax(model(x[i:i + batch_size].to(dev)), dim=1).cpu()
             for i in range(0, len(x), batch_size)]
    return torch.cat(parts).numpy() if parts else np.zeros((0, len(SENTIMENT_LABELS)))


def train(train_df, val_df=None, epochs: int = 5, batch_size: int = 128, lr: float = 1e-3,
          max_len: int = MAX_LEN, patience: int = 2, seed: int | None = None, verbose: bool = True):
    """Train on train_df (review_clean, sentiment_label). Returns the model with the best
    validation macro-F1. Without val_df, 10% of train_df is held out (stratified)."""
    seed = load_config()["split"]["random_seed"] if seed is None else seed
    set_seed(seed)
    if val_df is None:
        train_df, val_df = train_test_split(train_df, test_size=0.1, random_state=seed,
                                            stratify=train_df["sentiment_label"])

    vocab = build_vocab(train_df["review_clean"])
    x_train = texts_to_tensor(list(train_df["review_clean"]), vocab, max_len)
    y_train = torch.tensor(train_df["sentiment_label"].map(LABEL_TO_ID).to_numpy())
    x_val = texts_to_tensor(list(val_df["review_clean"]), vocab, max_len)
    y_val = val_df["sentiment_label"].map(LABEL_TO_ID).to_numpy()

    dev = device()
    model = RNNClassifier(len(vocab)).to(dev)
    model.vocab, model.max_len = vocab, max_len  # kept with the model for predict() and save()
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y_train.numpy(), len(SENTIMENT_LABELS)).to(dev))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)

    best_f1, best_state, bad_epochs = -1.0, None, 0
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        order = torch.randperm(len(x_train), generator=generator)
        total_loss = 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(x_train[idx].to(dev)), y_train[idx].to(dev))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * len(idx)

        val_pred = _probabilities(model, x_val).argmax(1)
        val_f1 = f1_score(y_val, val_pred, average="macro", labels=list(range(len(SENTIMENT_LABELS))),
                          zero_division=0)
        if verbose:
            print(f"epoch {epoch}: train loss {total_loss / len(order):.4f}, "
                  f"val macro-F1 {val_f1:.4f} ({time.time() - start:.0f}s)")
        if val_f1 > best_f1:
            best_f1, bad_epochs = val_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                if verbose:
                    print(f"early stopping: no improvement for {patience} epochs")
                break

    model.load_state_dict(best_state)
    model.best_val_f1 = best_f1
    return model


def predict(model, texts) -> tuple[list[str], list[float]]:
    """Return (labels, confidences) for each text. Confidence = softmax probability of the label."""
    x = texts_to_tensor(list(texts), model.vocab, model.max_len)
    probs = _probabilities(model, x)
    best = probs.argmax(1) if len(probs) else np.array([], dtype=int)
    labels = [SENTIMENT_LABELS[i] for i in best]
    confidences = [float(probs[row, i]) for row, i in enumerate(best)]
    return labels, confidences


# ---------------------------------------------------------------- save / load
def save(model: RNNClassifier, file) -> None:
    torch.save({"state_dict": model.state_dict(), "vocab": model.vocab, "max_len": model.max_len}, file)


def load(file) -> RNNClassifier:
    saved = torch.load(file, map_location="cpu", weights_only=False)
    model = RNNClassifier(len(saved["vocab"]))
    model.load_state_dict(saved["state_dict"])
    model.vocab, model.max_len = saved["vocab"], saved["max_len"]
    model.eval()
    return model


# ----------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the sentiment RNN.")
    parser.add_argument("--subset", type=int, default=None,
                        help="train on only N training reviews (quick check); test set stays full")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    seed = load_config()["split"]["random_seed"]
    train_df = pd.read_csv(path("processed_dir") / "train.csv")
    test_df = pd.read_csv(path("processed_dir") / "test.csv")
    if args.subset:
        train_df, _ = train_test_split(train_df, train_size=args.subset, random_state=seed,
                                       stratify=train_df["sentiment_label"])
    print(f"device: {device()}, train reviews: {len(train_df)}, test reviews: {len(test_df)}")

    model = train(train_df, epochs=args.epochs, batch_size=args.batch_size, seed=seed)

    out = path("models_dir")
    out.mkdir(parents=True, exist_ok=True)
    save(model, out / "sentiment_rnn.pt")

    from mi.common.evaluation import evaluate

    y_pred, _ = predict(model, test_df["review_clean"])
    metrics = evaluate(list(test_df["sentiment_label"]), y_pred, labels=SENTIMENT_LABELS,
                       module="sentiment", model="rnn")
    print(f"test accuracy {metrics['accuracy']:.4f}, macro-F1 {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
