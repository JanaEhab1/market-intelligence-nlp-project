"""GRU sentiment classifier. Owner: Habiba.

Part of the course requirement to use all of RNN, LSTM, GRU, HMM and
Transformer (see CONTRACT.md section 1). All sentiment models use the same
data, so the report can compare them on the same test set.

Input : data/processed/train.csv, test.csv (column review_clean -> sentiment_label,
        labels from mi.common.schemas.SENTIMENT_LABELS)
Model : embedding -> bidirectional GRU -> [mean-pool ; max-pool] over the real
        (non-padding) time steps -> dropout -> linear layer over 3 classes
        - the vocabulary is built from TRAIN only
        - a validation split is held out from TRAIN (never test) for early stopping
        - class weights in the loss (neutral is only ~9% of reviews)
        - after training, one bias added to the neutral score is tuned on the
          validation split (see tune_neutral_bias)
Output: models/sentiment_gru.pt (git-ignored)
        results/metrics_sentiment_gru.json  (via mi.common.evaluation.evaluate,
        module="sentiment", model="gru", on the FULL test set)
        reports/figures/cm_sentiment_gru.png
Run   : python -m mi.sentiment.gru                  (full run: a few min on a GPU, ~40 min on a laptop CPU;
                                                     notebooks/gru_colab.ipynb runs it on Colab)
        python -m mi.sentiment.gru --subset 5000    (quick check)
Tests : tests/test_sentiment_gru.py
Note  : own code; it does not import the other sentiment files.

How a GRU works (for the report): at every word the GRU updates one hidden
vector h. Two gates decide how: the reset gate r chooses how much of the old h
is used to build a candidate state, and the update gate z mixes the old h with
that candidate (h_new = (1 - z) * h + z * candidate). With only two gates and no
separate cell state it has fewer weights than an LSTM, but the gates still let
it keep information over long reviews, which a plain RNN struggles with.

Why mean + max pooling: the mean summarises the whole review, the max keeps the
strongest single signal (e.g. one "terrible" in a long review). Both use the
GRU outputs at every real word, not only the last one.

Reference: Cho et al. (2014), "Learning Phrase Representations using RNN
Encoder-Decoder for Statistical Machine Translation" (introduces the GRU).
"""
import argparse
import json
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from mi.common.config import load_config, path
from mi.common.schemas import SENTIMENT_LABELS

TEXT_COL, LABEL_COL = "review_clean", "sentiment_label"
PAD_ID, UNK_ID = 0, 1
SPECIALS = ["<pad>", "<unk>"]
MAX_TOKENS = 256  # longer reviews are cut (95% of reviews have under ~180 words)
NEUTRAL = SENTIMENT_LABELS.index("neutral")
# a GPU (e.g. Colab T4) when there is one, otherwise the laptop CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# words, numbers and contractions ("don't"), plus ! and ? which carry sentiment
_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[!?]")


# ---------------------------------------------------------------------------
# Text -> word ids
# ---------------------------------------------------------------------------
def tokenize(text) -> list[str]:
    """'Love it!! Don't buy the case' -> ['love', 'it', '!', '!', "don't", 'buy', 'the', 'case']"""
    if not isinstance(text, str):
        return []
    return _WORD.findall(text.lower())


def build_vocab(texts, min_freq: int = 2, max_size: int = 30_000) -> dict[str, int]:
    """Word -> id for words seen at least `min_freq` times (most frequent first).

    `max_size` counts the two special tokens. Ties in frequency are broken
    alphabetically so the same data always gives the same vocabulary.
    """
    freq = Counter()
    for text in texts:
        freq.update(tokenize(text))
    vocab = {tok: i for i, tok in enumerate(SPECIALS)}
    for word, n in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0])):
        if n < min_freq or len(vocab) >= max_size:
            break
        vocab[word] = len(vocab)
    return vocab


def to_ids(text, vocab: dict[str, int], max_tokens: int = MAX_TOKENS) -> list[int]:
    """Ids of the first `max_tokens` words; unknown -> <unk>; never empty."""
    ids = [vocab.get(tok, UNK_ID) for tok in tokenize(text)[:max_tokens]]
    return ids if ids else [UNK_ID]


def pad(id_lists: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack id lists into one (batch, longest) tensor filled with <pad>."""
    lengths = torch.tensor([len(x) for x in id_lists], dtype=torch.long)
    out = torch.full((len(id_lists), int(lengths.max())), PAD_ID, dtype=torch.long)
    for row, ids in enumerate(id_lists):
        out[row, : len(ids)] = torch.as_tensor(ids, dtype=torch.long)
    return out, lengths


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class GRUSentiment(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 100, hidden: int = 96,
                 n_classes: int = len(SENTIMENT_LABELS), dropout: float = 0.35):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, emb_dim=emb_dim, hidden=hidden,
                           n_classes=n_classes, dropout=dropout)
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_ID)
        self.gru = nn.GRU(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        # 2 directions x (mean, max) = 4 * hidden features
        self.head = nn.Linear(4 * hidden, n_classes)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """x: (batch, time) word ids, lengths: real length of each row -> logits (batch, 3)."""
        e = self.drop(self.emb(x))
        packed = pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True)  # (batch, longest, 2*hidden)
        lengths = lengths.to(out.device)
        real = (torch.arange(out.size(1), device=out.device)[None, :] < lengths[:, None]).unsqueeze(-1)
        mean = (out * real).sum(1) / lengths[:, None].clamp(min=1).to(out.dtype)
        biggest = out.masked_fill(~real, float("-inf")).max(1).values
        return self.head(self.drop(torch.cat([mean, biggest], dim=1)))


# ---------------------------------------------------------------------------
# Batching: reviews of similar length go together, so little time is spent on
# padding (median review is 25 words, a few are hundreds).
# ---------------------------------------------------------------------------
def length_batches(lengths, batch_size: int, rng: np.random.Generator | None = None):
    """Index batches grouped by length. With `rng` the grouping is randomised
    (for training); without it the order is simply shortest-first (for predicting)."""
    lengths = np.asarray(lengths)
    if rng is None:
        order = np.argsort(lengths, kind="stable")
        return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    # add a little noise to the lengths, sort, cut into batches, shuffle the batches
    noisy = lengths + rng.uniform(0, 4, size=len(lengths))
    order = np.argsort(noisy, kind="stable")
    batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    rng.shuffle(batches)
    return batches


@torch.no_grad()
def scores(model: GRUSentiment, id_lists: list[list[int]], batch_size: int = 1024) -> np.ndarray:
    """Log-probabilities (n, 3), rows in the same order as `id_lists`."""
    model.eval()
    device = next(model.parameters()).device
    out = np.empty((len(id_lists), model.config["n_classes"]), dtype=np.float32)
    for idx in length_batches([len(x) for x in id_lists], batch_size):
        x, lengths = pad([id_lists[i] for i in idx])
        out[idx] = torch.log_softmax(model(x.to(device), lengths), dim=1).cpu().numpy()
    return out


def decide(log_probs: np.ndarray, neutral_bias: float = 0.0) -> np.ndarray:
    """Class index per row after adding `neutral_bias` to the neutral log-probability."""
    adjusted = log_probs.copy()
    adjusted[:, NEUTRAL] += neutral_bias
    return adjusted.argmax(axis=1)


def tune_neutral_bias(log_probs: np.ndarray, y: np.ndarray,
                      grid=np.round(np.arange(-1.5, 0.51, 0.1), 2)) -> tuple[float, float]:
    """Pick the neutral bias with the best macro-F1 on the VALIDATION split.

    The class weights push the model to predict "neutral" more often than it
    really occurs; a negative bias pulls that back. Returns (bias, val macro-F1).
    Ties prefer the bias closest to 0 (the smallest change).
    """
    best = (-1.0, 0.0)
    for b in sorted(grid, key=abs):
        f1 = f1_score(y, decide(log_probs, b), average="macro")
        if f1 > best[0] + 1e-9:
            best = (f1, float(b))
    return best[1], best[0]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(train_df, val_df=None, epochs: int = 5, batch_size: int = 64, lr: float = 2e-3,
          patience: int = 2, seed: int = 42, verbose: bool = True) -> GRUSentiment:
    """Train on `train_df`, keep the epoch with the best validation macro-F1,
    then tune the neutral bias on the same validation split."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if val_df is None:  # 10% of TRAIN, stratified; the test set is never touched
        train_df, val_df = train_test_split(train_df, test_size=0.1, random_state=seed,
                                            stratify=train_df[LABEL_COL])

    label_id = {lab: i for i, lab in enumerate(SENTIMENT_LABELS)}
    vocab = build_vocab(train_df[TEXT_COL])
    x_tr = [to_ids(t, vocab) for t in train_df[TEXT_COL]]
    y_tr = np.array([label_id[l] for l in train_df[LABEL_COL]])
    x_va = [to_ids(t, vocab) for t in val_df[TEXT_COL]]
    y_va = np.array([label_id[l] for l in val_df[LABEL_COL]])

    # "balanced" class weights: n / (k * n_c), so every class adds the same total weight
    n_c = np.bincount(y_tr, minlength=len(SENTIMENT_LABELS)).astype(float)
    class_w = len(y_tr) / (len(SENTIMENT_LABELS) * np.maximum(n_c, 1.0))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_w, dtype=torch.float32, device=DEVICE))

    model = GRUSentiment(len(vocab)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # halve the learning rate when the validation score stops improving
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=0)
    if verbose:
        print(f"device={DEVICE} train={len(x_tr):,} val={len(x_va):,} vocab={len(vocab):,} "
              f"weights={np.round(class_w, 2).tolist()}")

    best_f1, best_state, waited, history = -1.0, None, 0, []
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        loss_sum = 0.0
        for idx in length_batches([len(x) for x in x_tr], batch_size, rng):
            x, lengths = pad([x_tr[i] for i in idx])
            y = torch.as_tensor(y_tr[idx], device=DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(x.to(DEVICE), lengths), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            loss_sum += loss.item() * len(idx)

        val_f1 = f1_score(y_va, decide(scores(model, x_va)), average="macro")
        sched.step(val_f1)
        history.append({"epoch": epoch, "train_loss": round(loss_sum / len(x_tr), 4),
                        "val_macro_f1": round(float(val_f1), 4)})
        if verbose:
            print(f"epoch {epoch}: loss={loss_sum / len(x_tr):.4f} val macro-F1={val_f1:.4f} "
                  f"({time.time() - start:.0f}s)")
        if val_f1 > best_f1:
            best_f1, waited = val_f1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= patience:
                if verbose:
                    print(f"stopping early: no gain for {patience} epochs")
                break

    model.load_state_dict(best_state)
    model.vocab = vocab
    model.neutral_bias, tuned_f1 = tune_neutral_bias(scores(model, x_va), y_va)
    model.history = history
    if verbose:
        print(f"best val macro-F1={best_f1:.4f}; neutral bias {model.neutral_bias:+.1f} "
              f"-> val macro-F1={tuned_f1:.4f}")
    return model


# ---------------------------------------------------------------------------
# Predict / save / load
# ---------------------------------------------------------------------------
def predict(model, texts) -> tuple[list[str], list[float]]:
    """Return (labels, confidences) for each text.

    The confidence is the model's probability of the chosen label (renormalised
    after the neutral bias, so the three values still sum to 1).
    """
    texts = list(texts)
    if not texts:
        return [], []
    logp = scores(model, [to_ids(t, model.vocab) for t in texts])
    logp[:, NEUTRAL] += getattr(model, "neutral_bias", 0.0)
    probs = np.exp(logp - logp.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    picked = probs.argmax(axis=1)
    return [SENTIMENT_LABELS[i] for i in picked], probs.max(axis=1).round(4).tolist()


def save(model: GRUSentiment, file) -> None:
    torch.save({"config": model.config, "weights": model.state_dict(), "vocab": model.vocab,
                "neutral_bias": model.neutral_bias,
                "history": getattr(model, "history", [])}, file)


def load(file) -> GRUSentiment:
    ckpt = torch.load(file, map_location="cpu")
    model = GRUSentiment(**ckpt["config"])
    model.load_state_dict(ckpt["weights"])
    model.vocab = ckpt["vocab"]
    model.neutral_bias = ckpt.get("neutral_bias", 0.0)
    model.history = ckpt.get("history", [])
    return model.eval()


# ---------------------------------------------------------------------------
# Full run
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Train and evaluate the GRU sentiment model.")
    ap.add_argument("--subset", type=int, help="train on only N rows (quick check)")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--evaluate-only", action="store_true",
                    help="load the saved model and only evaluate it")
    args = ap.parse_args()

    seed = load_config()["split"]["random_seed"]
    # a subset run gets its own name, so it never overwrites the real results
    name = "gru" if not args.subset else f"gru_subset{args.subset}"
    model_file = path("models_dir") / f"sentiment_{name}.pt"
    test_df = pd.read_csv(path("processed_dir") / "test.csv")

    if args.evaluate_only:
        model = load(model_file)
    else:
        train_df = pd.read_csv(path("processed_dir") / "train.csv")
        if args.subset:
            train_df = train_df.sample(n=args.subset, random_state=seed)
        start = time.time()
        model = train(train_df, epochs=args.epochs, seed=seed)
        print(f"training took {(time.time() - start) / 60:.1f} min")
        model_file.parent.mkdir(parents=True, exist_ok=True)
        save(model, model_file)
        print(f"saved {model_file}")

    from mi.common.evaluation import evaluate

    y_pred, _ = predict(model, test_df[TEXT_COL])
    metrics = evaluate(test_df[LABEL_COL].tolist(), y_pred, labels=SENTIMENT_LABELS,
                       module="sentiment", model=name)
    print(f"TEST n={metrics['n_test']:,} accuracy={metrics['accuracy']:.4f} "
          f"macro-F1={metrics['macro_f1']:.4f}")

    settings = {"model": name, **model.config, "neutral_bias": model.neutral_bias,
                "max_tokens": MAX_TOKENS, "history": model.history}
    with open(path("results_dir") / f"sentiment_{name}_settings.json", "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)


if __name__ == "__main__":
    main()
