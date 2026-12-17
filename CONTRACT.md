# Team Contract: Market Intelligence NLP (Project 23)

**Team:** Jana · Habiba · Nada  **Deadline:** 7 January 2027

All three of us agree to this file. Changes to it go through a Pull Request that Jana approves.

---

## 0. What to do now (updated 14 Dec)

**Latest changes:**
- The data is ready on `main`.
- The BiLSTM is done.
- The TA requires **all five** techniques, so every member now owns two models (see §1).
- The LDA and TF-IDF baselines are dropped.

**Everyone, once:**
1. Get the latest `main` and the new library:
   ```bash
   git checkout main && git pull
   git checkout <your-branch> && git merge main
   .venv\Scripts\python.exe -m pip install -r requirements.txt   # adds hmmlearn
   ```
2. Read §1 (who owns which model) and §6 (the timeline). If you disagree with the split, say so in the group **now**, and we change it with a new PR.

| Who | To do | By |
|---|---|---|
| **Jana** | Ask the TA whether the five techniques are per project or per student, and tell the group | 15 Dec |
| | EDA notebook `notebooks/eda.ipynb` | 16 Dec |
| | **HMM** sentiment model in `src/mi/sentiment/hmm.py` + metrics | 24 Dec |
| | `results/sentiment_predictions.csv` (best sentiment model) and `results/keywords.json` | 24 Dec |
| **Habiba** | ✅ Aspect list agreed (§3a, 14 Dec). Hand-label the shared 250 into `data/sample/aspects_labeled.csv` | 20 Dec |
| | Remove LDA from the `src/mi/topics/model.py` docstring: BERTopic only | 20 Dec |
| | First BERTopic run | 20 Dec |
| | **GRU** sentiment model in `src/mi/sentiment/gru.py` + `tests/test_sentiment_gru.py` + metrics | 24 Dec |
| | Final topics + metrics, `results/topics.csv` and `topic_info.csv` | 24 Dec |
| | Competitor code (on mock files until the real ones exist) | 24 Dec |
| **Nada** | ✅ Intent labels agreed (§3a, 14 Dec). Hand-label the shared 250 into `data/sample/intent_labeled.csv` | 20 Dec |
| | ✅ Removed the TF-IDF baseline from the `src/mi/intent/classify.py` docstring: zero-shot only | 14 Dec |
| | First zero-shot run | 20 Dec |
| | **RNN** sentiment model in `src/mi/sentiment/rnn.py` + `tests/test_sentiment_rnn.py` + metrics | 24 Dec |
| | Zero-shot metrics + `results/intent_predictions.csv` | 24 Dec |
| | Dashboard (on mock files), including a page comparing the four sentiment models | 24 Dec |

**Tips for the GRU and RNN:**
- The stubs (`gru.py`, `rnn.py`) say what goes in and comes out.
- `src/mi/sentiment/lstm.py` shows one way to do it: data loading, vocabulary, class weights, early stopping and `evaluate()`. Read it to understand the steps, but **write your own code**. Don't import it or copy it.
- Develop with a small subset first. The full run takes about 40 min on a laptop CPU.

---

## 1. Who owns what

You edit **only your own folders**. If you need something changed in someone else's folder, open an issue or ask them.

| Member | Owns | Delivers |
|---|---|---|
| **Jana** | `src/mi/data/`, `src/mi/sentiment/` (except `gru.py` and `rnn.py`), `src/mi/keywords/`, `notebooks/eda.ipynb` | Clean data + split + EDA, sentiment **LSTM** + **HMM**, keywords per brand |
| **Habiba** | `src/mi/topics/`, `src/mi/competitors/`, `src/mi/sentiment/gru.py`, her notebooks (see §4) | Topics/aspects with **BERTopic (Transformer)**, checked on 250 hand-labelled reviews; sentiment **GRU**; competitor analysis (pain points, strengths, opportunities) |
| **Nada** | `src/mi/intent/`, `src/mi/dashboard/`, `src/mi/sentiment/rnn.py`, her notebooks (see §4) | Intent with a **zero-shot Transformer**, checked on 250 hand-labelled reviews; sentiment **RNN**; Streamlit dashboard + live demo |

### The course requires all five techniques

On 14 Dec the TA wrote: *"in any project, apply ALL of the following: RNN, LSTM, GRU, HMM, Transformer"*. So the project uses all five, and they are shared out **fairly**: every member owns exactly **two** of them.

- RNN, LSTM, GRU and HMM all classify **sentiment**. It's the only task with enough labels to train them (117k reviews), and since they all use the same `train.csv` / `test.csv`, the report can compare them in one table.
- The 250 hand labels are only enough to *check* a model, not to train one. So topics and intent use Transformers that need no training on our labels.
- `src/mi/sentiment/` is shared by file. Each person edits only their own files and writes their own code: these files never import each other.

### Why this split is fair

| | Jana | Habiba | Nada |
|---|---|---|---|
| **Model 1** (with metrics) | Sentiment **LSTM** (BiLSTM, done) | Topics **Transformer** (BERTopic) | Intent **Transformer** (zero-shot) |
| **Model 2** (with metrics) | Sentiment **HMM** | Sentiment **GRU** | Sentiment **RNN** |
| **Accuracy + confusion matrix on** | sentiment test split (29,335 reviews) | 250 reviews she labels with an aspect + the sentiment test split | 250 reviews she labels with an intent + the sentiment test split |
| **Analysis / application part** | Keywords per brand | Competitor analysis | Dashboard, including a page comparing the sentiment models |
| **Final-delivery duty** | Data pipeline (done), merge the report, submit | Merge the slides | Live demo, clean-clone run-through |

Fine-tuning DistilBERT for sentiment is now **optional** (Jana, if there's time), since BERTopic and zero-shot already cover the Transformer requirement. The LDA and TF-IDF baselines are dropped: they aren't on the TA's list.

**Shared files.** Everyone depends on these, so **tell the others before you change them** (the change still goes through a PR, like everything else):
`src/mi/common/`, `configs/config.yaml`, `requirements.txt`, `README.md`, `CONTRACT.md`, `pyproject.toml`.

Tests: each member writes tests for their own module in `tests/test_<module>.py`, and for their sentiment model in `tests/test_sentiment_<model>.py` (e.g. `test_sentiment_gru.py`).

---

## 2. Data contract (fixed)

### Getting the dataset: Kaggle API

- **Dataset:** [Amazon Reviews: Unlocked Mobile Phones](https://www.kaggle.com/datasets/PromptCloudHQ/amazon-reviews-unlocked-mobile-phones) (PromptCloud, Kaggle). The slug `PromptCloudHQ/amazon-reviews-unlocked-mobile-phones` is set in `configs/config.yaml`.
- **Everyone downloads it the same way**, with the Kaggle API: `python scripts/download_data.py`, which puts it in `data/raw/`. So all three of us have byte-identical raw data.
- **Each member uses their own Kaggle account.** Log in once per laptop with `kaggle auth login`, or with an API token. The steps are in the README, under "Get the data".
- **The data never goes on GitHub, and nobody shares the files by hand** (WhatsApp, Drive, …). `data/raw/` and `data/processed/` are git-ignored. If your data looks different, re-run the script; don't copy someone else's files.
- **Your Kaggle token is like a password.** Keep it only in `C:\Users\<you>\.kaggle\`, and never commit it, paste it in chat, or put it in a notebook. `.gitignore` blocks `kaggle.json` and `access_token`.
- After downloading, run `python -m mi.data.preprocess` to get the processed files below. That produces the same split on every laptop.

### Processed files

Everyone uses the same processed files. **Nobody re-cleans or re-splits on their own.**

- `data/processed/clean.csv`: 146,675 unique reviews from 22 brands (out of 413,840 raw rows). The cleaning rules:
  - Amazon copies one review onto every colour/version listing, so **each review text is kept once**. Otherwise the same review would land in both train and test and inflate accuracy.
  - An empty brand is filled from the product name ("Apple iPhone 6…" gives Apple), and brand spellings are merged ("LG Electronics" becomes LG). The rules are in `configs/config.yaml`.
  - Brands with fewer than 500 reviews, and reviews under 5 characters, are dropped.
- `data/processed/train.csv` / `test.csv`: stratified **80/20**, `random_seed = 42`
- `data/sample/sample.csv`: 999 real reviews (333 per sentiment class), with the same columns, committed to the repo. Habiba and Nada pick their 250 reviews to hand-label from this file.

The columns, in this order (defined in `src/mi/common/schemas.py`):

| column | meaning |
|---|---|
| `review_id` | unique int, the key used to join every result file |
| `product_name` | phone model |
| `brand` | one name per brand (e.g. `LG`, `BLU`, `Samsung`) |
| `price` | float, may be empty |
| `rating` | 1–5 stars |
| `review_text` | original text (use for transformers) |
| `review_clean` | cleaned lower-case text (use for RNN / LSTM / GRU / HMM) |
| `sentiment_label` | `negative` (1–2★), `neutral` (3★), `positive` (4–5★) |

---

## 3. Hand-off contract (`results/`)

Modules never import each other's code. They pass results **only through files in `results/`**, always keyed by `review_id`. The column lists live in `RESULT_FILES` in `src/mi/common/schemas.py`.

| File | Written by | Read by |
|---|---|---|
| `sentiment_predictions.csv` (review_id, model, sentiment, confidence) | Jana | Habiba, Nada |
| `keywords.json` (brand → positive/negative keyword lists) | Jana | Nada |
| `topics.csv` (review_id, topic_id, topic_label) + `topic_info.csv` | Habiba | Nada |
| `competitor_summary.csv` | Habiba | Nada |
| `intent_predictions.csv` (review_id, intent, confidence) | Nada | Habiba |
| `metrics_*.json` + `reports/figures/*.png` | everyone | Nada (dashboard), Jana (report), Habiba (slides) |
| `intent_zeroshot_settings.json` (hypothesis template + "other" threshold chosen on the 50 dev labels) | Nada | Nada (dashboard) |
| `mock/` (fake files in exactly these formats, from `python -m mi.dashboard.mock`; numbers are **not** real) | Nada | anyone building on mocks (e.g. Habiba's competitor code) |

Hand-labelled files are committed in `data/sample/`:
- `aspects_labeled.csv` (review_id, aspect), by Habiba
- `intent_labeled.csv` (review_id, intent), by Nada

Both use the **same 250 reviews** from `sample.csv`, listed in `label_ids_250.csv` (see §3a).

Every model is evaluated with `evaluate()`. That way all accuracy, F1 and confusion-matrix figures look the same in the report.

---

## 3a. Labelling agreement (Nada & Habiba)

**Agreed by Nada and Habiba on 14 Dec.** Habiba owns the aspect list, Nada the intent list. The label lists are in code in `src/mi/common/schemas.py` (`INTENT_LABELS`, `ASPECT_LABELS`).

**Which reviews.** We both label the **same 250 reviews**: `sample.csv.sample(n=250, random_state=42)`. `python -m mi.intent.label_sheet` writes their ids to `data/sample/label_ids_250.csv` (committed). Using the same reviews lets us cross-check intent × aspect (e.g. complaints about the battery).

**Files.** Two files, so nobody edits the other's file:
- `data/sample/intent_labeled.csv`: `review_id,intent` (Nada)
- `data/sample/aspects_labeled.csv`: `review_id,aspect` (Habiba)

Each has exactly the 250 ids from `label_ids_250.csv`, and every label is spelled exactly as in `schemas.py`.

**One label per review: the dominant one.** If a review mixes things ("great screen but the battery dies in 3 hours"), pick what the review is *mainly* about. If praise and complaint are really balanced, use `complaint`, because complaints are the actionable signal. For the aspect, pick the one talked about most; if none clearly dominates, use `other`.

**Intent labels (Nada)**

| label | meaning | example |
|---|---|---|
| `complaint` | reports a problem, defect or disappointment | "Stopped charging after two weeks." |
| `praise` | mainly says what is good about the phone | "Love it, fast and the camera is great." |
| `suggestion` | wishes for or recommends a missing feature or change | "Good phone, but they should add an SD card slot." |
| `comparison` | mainly compares with another phone or brand | "Much better than my old Galaxy S5." |
| `other` | none of the above: shipping note, off-topic, too short to tell | "Gift for my dad." |

**Aspect labels (Habiba)**

| label | covers |
|---|---|
| `battery` | battery life, charging |
| `camera` | photos, video |
| `screen` | display, touch, size, brightness |
| `price` | value for money, cost |
| `performance` | speed, lag, apps, software, memory |
| `delivery_seller` | shipping, packaging, seller, refurbished/used condition |
| `durability` | breaks, stops working, build quality over time |
| `other` | no single aspect dominates, or none of the above |

**Honest evaluation.** The zero-shot models aren't trained on these labels, but we do choose prompts and thresholds. So the 250 are split (seed 42) into **50 dev** reviews, used for those choices, and **200 test** reviews, used only for the final `evaluate()` metrics and confusion matrix.

---

## 4. Git rules (to avoid merge conflicts)

1. **Nobody pushes to `main` directly.** Work on your own branch. When a task is done, push the branch and open a Pull Request.
   **Jana reviews and approves every PR.** Only after her approval can it be merged into `main`. GitHub enforces this: `main` is protected and `.github/CODEOWNERS` makes Jana the required reviewer.
   If you push new commits after the approval, the PR needs approving again.
2. **Branch per task**, named `<name>/<task>`, for example `jana/bilstm`, `habiba/bertopic`, `nada/dashboard-overview`.
3. **Start every day with**
   ```bash
   git checkout main && git pull
   git checkout <your-branch> && git merge main
   ```
4. **Small PRs, often.** Open one at least every 2–3 days. Large late PRs are what cause conflicts.
5. **Notebooks:**
   - Notebooks are named by **topic only**, with no person's name, e.g. `eda.ipynb` or `topics.ipynb`. Before you create one, check that the name isn't taken.
   - Each notebook still has one owner: write it in the group chat when you create one.
   - Never edit another person's notebook.
   - **Clear all outputs before committing** (Kernel → Restart & Clear Output).
   - Reusable code moves from notebooks into `src/`.
6. **Never commit** data, model weights or Kaggle tokens (`kaggle.json`, `access_token`). `.gitignore` already blocks them, so don't force-add them.
7. **Commit messages:** `module: what changed`, for example `sentiment: add BiLSTM training loop`.
8. **Adding a library:** open a small PR that only touches `requirements.txt`, then tell the others to `pip install -r requirements.txt`.
9. **Reviews:** Jana reviews PRs within 24 hours. If she asks for changes, push them to the same branch and the PR updates by itself.

---

## 5. Order of work: who waits for whom

```
Jana: data + sample.csv (DONE) ──┬──> Jana: LSTM (done), HMM, keywords ─┐
                                 ├──> Habiba: BERTopic, GRU ───────────┼──> Habiba: competitors (real) ──> Nada: dashboard (real data)
                                 └──> Nada: zero-shot intent, RNN ─────┘
Waits for nobody: Habiba & Nada hand-label · Nada builds dashboard on MOCK files · Habiba writes competitor code on MOCK files
```

- **The data is done** (13 Dec). `data/processed/` is made by `python -m mi.data.preprocess`, and `sample.csv` is on `main`. So nobody waits on anything to start.
- **Nobody sits idle meanwhile.**
  - Habiba and Nada label their 250 reviews from `sample.csv` now.
  - GRU, RNN and HMM need only `train.csv` / `test.csv`, so they can start today.
  - Habiba writes the competitor code and Nada builds the dashboard. Both work on **mock** result files that follow section 3 exactly, so once the real files exist, it just works.
- **The competitor analysis (Habiba)** needs the real sentiment (Jana), topics (Habiba) and intent (Nada) results by **24 Dec**.
- **The dashboard on real data (Nada)** needs `competitor_summary.csv` (Habiba) by **28 Dec**.
- **The report and slides** need the final metrics, from **30 Dec**.

---

## 6. Timeline

| By | Jana | Habiba | Nada |
|---|---|---|---|
| **16 Dec** | Data + `sample.csv` (done 13 Dec), EDA notebook | Env + Kaggle setup, aspect list agreed | Env + Kaggle setup, intent labels agreed, dashboard shell on mocks |
| **20 Dec** | BiLSTM + metrics (done) | 250 aspect labels committed, first BERTopic | 250 intent labels committed, first zero-shot run |
| **24 Dec** | HMM + metrics, `sentiment_predictions.csv` (best sentiment model), `keywords.json` | Final topics + metrics, `topics.csv`; **GRU + metrics**; competitor code on mocks | Zero-shot intent + metrics, `intent_predictions.csv`; **RNN + metrics** |
| **28 Dec** | Report: intro, data, sentiment sections | `competitor_summary.csv` on real data | Dashboard on real data |
| **30 Dec** | Integration check · all metrics final | Integration check | Integration check |
| **4 Jan** | Report merged | Slides merged | Clean-clone run-through, demo script |
| **6 Jan** | Rehearse, final fixes, freeze `main` | ← same | ← same |
| **7 Jan** | **Submit** | | |

---

## 7. Documentation & presentation

- Each member writes **their own section** of the report (`docs/`) and their own slides: method, dataset use, results, confusion matrices.
- Jana merges the final report, Habiba merges the slides, and Nada owns the live demo (the dashboard).
- In the presentation, each member presents their own two models and their confusion matrices. The report has one table comparing the four sentiment models (RNN, LSTM, GRU, HMM) on the same test set.
- **Plagiarism means zero marks.** Write everything in our own words, and cite every dataset, paper, pre-trained model and tutorial we use.

---

## 8. Communication

- Blocked or a bug in someone else's part → open a **GitHub Issue** and tag the owner.
- Weekly sync (time agreed by the team) plus a short daily "what I did / what's next" message in the group chat.
- If you'll miss a milestone, say so **as early as you know**, not on the day.

---

**Agreed:** ☐ Jana ☐ Habiba ☑ Nada  (tick in your first PR)
