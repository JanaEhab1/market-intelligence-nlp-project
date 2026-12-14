"""BiLSTM baseline sentiment classifier. Owner: Jana.

Input : data/processed/train.csv, test.csv (column review_clean -> sentiment_label)
Output: models/sentiment_bilstm.pt
        results/metrics_sentiment_bilstm.json  (via mi.common.evaluation.evaluate)
        reports/figures/cm_sentiment_bilstm.png
Run   : python -m mi.sentiment.lstm                 (full run)
        python -m mi.sentiment.lstm --subset 10000  (quick check while developing)

How it works, step by step:
  1. tokenize   - split each cleaned review into words
  2. build_vocab- give every frequent TRAIN word an id (test words never leak in)
  3. encode     - turn a review into a list of ids, cut to MAX_LEN tokens
  4. model      - embedding -> bidirectional LSTM -> linear layer over 3 classes
  5. train      - weighted cross-entropy (neutral is only ~9%), early stopping
                  on a validation split taken from TRAIN, never from test
  6. evaluate   - accuracy, macro-F1 and confusion matrix on the full test set
"""
import argparse
import random
import re
from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from mi.common.config import load_config, path
from mi.common.schemas import SENTIMENT_LABELS

PAD, UNK = "<pad>", "<unk>"  # ids 0 and 1 in every vocabulary
MAX_LEN = 200                # ~95% of reviews are shorter than this
TEXT_COL, LABEL_COL = "review_clean", "sentiment_label"
LABEL2ID = {label: i for i, label in enumerate(SENTIMENT_LABELS)}

_TOKEN_RE = re.compile(r"[a-z0-9']+")


# --------------------------------------------------------------------------
# 1-3. Text -> numbers
# --------------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    """'Great phone, 5 stars!' -> ['great', 'phone', '5', 'stars']"""
    return _TOKEN_RE.findall(str(text).lower())


def build_vocab(texts, min_freq: int = 2, max_size: int = 30_000) -> dict[str, int]:
    """Map each word seen at least `min_freq` times to an id, most frequent first.

    Words that are rarer, or beyond `max_size`, become <unk> later.
    """
    counts = Counter(tok for text in texts for tok in tokenize(text))
    vocab = {PAD: 0, UNK: 1}
    for word, n in counts.most_common():
        if n < min_freq or len(vocab) >= max_size:
            break
        vocab[word] = len(vocab)
    return vocab


def encode(text: str, vocab: dict[str, int], max_len: int = MAX_LEN) -> list[int]:
    """Word ids for one review; unknown words -> <unk>; at least one token."""
    ids = [vocab.get(tok, 1) for tok in tokenize(text)[:max_len]]
    return ids or [1]


def make_batch(id_lists: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad a batch only up to its own longest review (much faster than always 200)."""
    lengths = torch.tensor([len(ids) for ids in id_lists])
    batch = torch.zeros(len(id_lists), int(lengths.max()), dtype=torch.long)
    for i, ids in enumerate(id_lists):
        batch[i, : len(ids)] = torch.tensor(ids)
    return batch, lengths


# --------------------------------------------------------------------------
# 4. Model
# --------------------------------------------------------------------------
class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab: dict[str, int], embed_dim: int = 128, hidden_dim: int = 128,
                 n_classes: int = len(SENTIMENT_LABELS), dropout: float = 0.3):
        super().__init__()
        self.vocab = vocab  # kept with the model so predict() can encode new text
        self.hparams = dict(embed_dim=embed_dim, hidden_dim=hidden_dim, dropout=dropout)
        self.class_scale = [1.0] * n_classes  # see NEUTRAL_SCALE
        self.embedding = nn.Embedding(len(vocab), embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden_dim, n_classes)

    def forward(self, batch: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = self.dropout(self.embedding(batch))
        # Packing tells the LSTM where each review really ends, so padding is ignored.
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        # h_n[-2] = last state reading left->right, h_n[-1] = reading right->left
        h = torch.cat([h_n[-2], h_n[-1]], dim=1)
        return self.out(self.dropout(h))  # raw scores (logits) for the 3 classes


# --------------------------------------------------------------------------
# 5. Training
# --------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _batch_order(lengths, batch_size: int, shuffle: bool) -> list[np.ndarray]:
    """Group reviews of similar length into the same batch ("bucketing").

    One long review in a batch forces padding of the whole batch, so random
    batches are ~5x slower on CPU. For training we shuffle, then sort inside
    chunks of 50 batches and shuffle the batch order, so batches stay random.
    """
    lengths = np.asarray(lengths)
    if not shuffle:  # prediction: simply sort everything by length
        order = np.argsort(lengths, kind="stable")
        return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    order = np.random.permutation(len(lengths))
    chunk = batch_size * 50
    batches = []
    for c in range(0, len(order), chunk):
        part = order[c : c + chunk]
        part = part[np.argsort(lengths[part], kind="stable")]
        batches += [part[i : i + batch_size] for i in range(0, len(part), batch_size)]
    np.random.shuffle(batches)
    return batches


def _batches(ids, labels=None, batch_size: int = 128, shuffle: bool = False):
    for idx in _batch_order([len(x) for x in ids], batch_size, shuffle):
        batch, lengths = make_batch([ids[i] for i in idx])
        y = None if labels is None else torch.tensor([labels[i] for i in idx])
        yield idx, batch, lengths, y


@torch.no_grad()
def _predict_ids(model, ids, batch_size: int = 512) -> np.ndarray:
    """Class probabilities, shape (n_texts, 3), in the same order as `ids`."""
    model.eval()
    probs = np.zeros((len(ids), len(SENTIMENT_LABELS)), dtype=np.float32)
    for idx, batch, lengths, _ in _batches(ids, batch_size=batch_size):
        probs[idx] = torch.softmax(model(batch, lengths), dim=1).numpy()
    return probs


def train(train_df, val_df=None, epochs: int = 5, batch_size: int = 128, lr: float = 1e-3,
          patience: int = 2, seed: int = 42, verbose: bool = True) -> BiLSTMClassifier:
    """Train on `train_df`; keep the epoch with the best validation macro-F1."""
    set_seed(seed)
    if val_df is None:  # hold out 10% of TRAIN for early stopping
        train_df, val_df = train_test_split(train_df, test_size=0.1, random_state=seed,
                                            stratify=train_df[LABEL_COL])

    vocab = build_vocab(train_df[TEXT_COL])
    x_train = [encode(t, vocab) for t in train_df[TEXT_COL]]
    y_train = [LABEL2ID[l] for l in train_df[LABEL_COL]]
    x_val = [encode(t, vocab) for t in val_df[TEXT_COL]]
    y_val = [LABEL2ID[l] for l in val_df[LABEL_COL]]

    # Class weights: rare classes (neutral) count more in the loss.
    # weight_c = n_samples / (n_classes * n_samples_in_c)
    counts = np.bincount(y_train, minlength=len(SENTIMENT_LABELS))
    weights = len(y_train) / (len(SENTIMENT_LABELS) * np.maximum(counts, 1))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float))

    model = BiLSTMClassifier(vocab)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    if verbose:
        print(f"train={len(x_train):,}  val={len(x_val):,}  vocab={len(vocab):,}  "
              f"class weights={np.round(weights, 2).tolist()}")

    best_f1, best_state, bad_epochs = -1.0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for _, batch, lengths, y in _batches(x_train, y_train, batch_size, shuffle=True):
            optimizer.zero_grad()
            loss = loss_fn(model(batch, lengths), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # avoid exploding gradients
            optimizer.step()
            total_loss += loss.item() * len(y)

        val_pred = _predict_ids(model, x_val).argmax(axis=1)
        val_f1 = f1_score(y_val, val_pred, average="macro")
        if verbose:
            print(f"epoch {epoch}: train loss={total_loss / len(x_train):.4f}  val macro-F1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1, bad_epochs = val_f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                if verbose:
                    print(f"early stopping: no improvement for {patience} epochs")
                break

    model.load_state_dict(best_state)
    if verbose:
        print(f"best val macro-F1={best_f1:.4f}")
    return model


# --------------------------------------------------------------------------
# Prediction, saving, loading
# --------------------------------------------------------------------------
# The class weights make the model say "neutral" too often (18% of test
# predictions vs 9% of real labels). Before choosing a class we multiply the
# neutral probability by this factor. 0.45 was chosen on the VALIDATION split
# (never the test set): it keeps the best macro-F1 there (0.706 vs 0.701)
# and brings the neutral share down to the real one (9.6%).
NEUTRAL_SCALE = 0.45


def predict(model, texts) -> tuple[list[str], list[float]]:
    """Return (labels, confidences) for each text."""
    ids = [encode(t, model.vocab) for t in texts]
    if not ids:
        return [], []
    probs = _predict_ids(model, ids) * np.asarray(model.class_scale, dtype=np.float32)
    probs /= probs.sum(axis=1, keepdims=True)  # back to probabilities that sum to 1
    labels = [SENTIMENT_LABELS[i] for i in probs.argmax(axis=1)]
    return labels, probs.max(axis=1).round(4).tolist()


def save(model: BiLSTMClassifier, file) -> None:
    torch.save({"state_dict": model.state_dict(), "vocab": model.vocab,
                "hparams": model.hparams, "class_scale": model.class_scale}, file)


def load(file) -> BiLSTMClassifier:
    ckpt = torch.load(file, map_location="cpu")
    model = BiLSTMClassifier(ckpt["vocab"], **ckpt["hparams"])
    model.load_state_dict(ckpt["state_dict"])
    model.class_scale = ckpt.get("class_scale", [1.0] * len(SENTIMENT_LABELS))
    model.eval()
    return model


# --------------------------------------------------------------------------
# 6. Full pipeline
# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the BiLSTM baseline.")
    parser.add_argument("--subset", type=int, default=None,
                        help="use only N training rows (fast development run)")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--evaluate-only", action="store_true",
                        help="skip training: load the saved model and evaluate it again")
    parser.add_argument("--neutral-scale", type=float, default=NEUTRAL_SCALE,
                        help="factor for the neutral probability (1 = no change)")
    args = parser.parse_args()

    seed = load_config()["split"]["random_seed"]
    set_seed(seed)

    # A subset run is tagged so it never overwrites the real baseline's files.
    name = "bilstm" if not args.subset else f"bilstm_subset{args.subset}"
    out = path("models_dir")
    test_df = pd.read_csv(path("processed_dir") / "test.csv")

    if args.evaluate_only:
        model = load(out / f"sentiment_{name}.pt")
    else:
        train_df = pd.read_csv(path("processed_dir") / "train.csv")
        if args.subset:
            train_df, _ = train_test_split(train_df, train_size=args.subset, random_state=seed,
                                           stratify=train_df[LABEL_COL])
        model = train(train_df, epochs=args.epochs, seed=seed)

    model.class_scale[LABEL2ID["neutral"]] = args.neutral_scale
    out.mkdir(parents=True, exist_ok=True)
    save(model, out / f"sentiment_{name}.pt")  # save first: training is the slow part
    print(f"saved {out / f'sentiment_{name}.pt'} (neutral scale {args.neutral_scale})")

    from mi.common.evaluation import evaluate

    y_pred, _ = predict(model, test_df[TEXT_COL])
    metrics = evaluate(test_df[LABEL_COL].tolist(), y_pred, labels=SENTIMENT_LABELS,
                       module="sentiment", model=name)
    print(f"TEST  accuracy={metrics['accuracy']:.4f}  macro-F1={metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
