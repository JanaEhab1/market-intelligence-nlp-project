# Team Contract: Market Intelligence NLP (Project 23)

**Team:** Jana · Habiba · Nada  **Deadline:** 7 January 2027

All three of us agree to this file. Changing it needs a PR that all three approve.

---

## 1. Who owns what

You edit **only your own folders**. If you need something changed in someone else's folder, open an issue or ask them.

| Member | Owns | Delivers |
|---|---|---|
| **Jana** | `src/mi/data/`, `src/mi/sentiment/`, `notebooks/jana_*` | Clean data + split, BiLSTM baseline, DistilBERT, sentiment metrics & predictions |
| **Habiba** | `src/mi/topics/`, `src/mi/keywords/`, `src/mi/intent/`, `notebooks/habiba_*` | Topics (BERTopic + LDA baseline), keywords, intent (hand-labels + zero-shot) |
| **Nada** | `src/mi/competitors/`, `src/mi/dashboard/`, `notebooks/nada_*` | Competitor analysis, pain points & opportunities, Streamlit dashboard |

**Shared files.** These change only through a PR that **another member approves**:
`src/mi/common/`, `configs/config.yaml`, `requirements.txt`, `README.md`, `CONTRACT.md`, `pyproject.toml`.

Tests: each member writes tests for their own module in `tests/test_<module>.py`.

---

## 2. Data contract (fixed)

Everyone uses the same processed files. **Nobody re-cleans or re-splits on their own.**

- `data/processed/clean.csv`: all usable reviews
- `data/processed/train.csv` / `test.csv`: stratified **80/20**, `random_seed = 42`
- `data/sample/sample.csv`: ~1000 real rows with the same columns, committed to the repo

The columns, in this order (defined in `src/mi/common/schemas.py`):

| column | meaning |
|---|---|
| `review_id` | unique int, the key used to join every result file |
| `product_name` | phone model |
| `brand` | brand name, title case |
| `price` | float, may be empty |
| `rating` | 1–5 stars |
| `review_text` | original text (use for transformers) |
| `review_clean` | cleaned lower-case text (use for LSTM / LDA / TF-IDF) |
| `sentiment_label` | `negative` (1–2★), `neutral` (3★), `positive` (4–5★) |

---

## 3. Hand-off contract (`results/`)

Modules never import each other's code. They pass results **only through files in `results/`**, always keyed by `review_id`. The column lists live in `RESULT_FILES` in `src/mi/common/schemas.py`.

| File | Written by | Read by |
|---|---|---|
| `sentiment_predictions.csv` (review_id, model, sentiment, confidence) | Jana | Nada |
| `topics.csv` (review_id, topic_id, topic_label) + `topic_info.csv` | Habiba | Nada |
| `keywords.json` (brand → positive/negative keyword lists) | Habiba | Nada |
| `intent_predictions.csv` (review_id, intent, confidence) | Habiba | Nada |
| `competitor_summary.csv` | Nada | dashboard |
| `metrics_<module>_<model>.json` | everyone, via `mi.common.evaluation.evaluate()` | dashboard, report |

Every model is evaluated with `evaluate()`. That way all accuracy, F1 and confusion-matrix figures look the same in the report.

---

## 4. Git rules (to avoid merge conflicts)

1. **Never push to `main`.** It is protected, so every change goes through a Pull Request with **1 approval**.
2. **Branch per task**, named `<name>/<task>`, for example `jana/bilstm`, `habiba/bertopic`, `nada/dashboard-overview`.
3. **Start every day with**
   ```bash
   git checkout main && git pull
   git checkout <your-branch> && git merge main
   ```
4. **Small PRs, often.** Open one at least every 2–3 days. Large late PRs are what cause conflicts.
5. **Notebooks:**
   - Each notebook has one owner, and its name starts with that owner: `jana_eda.ipynb`.
   - Never edit another person's notebook.
   - **Clear all outputs before committing** (Kernel → Restart & Clear Output).
   - Reusable code moves from notebooks into `src/`.
6. **Never commit** data, model weights or `kaggle.json`. `.gitignore` already blocks them, so don't force-add them.
7. **Commit messages:** `module: what changed`, for example `sentiment: add BiLSTM training loop`.
8. **Adding a library:** open a small PR that only touches `requirements.txt`, then tell the others to `pip install -r requirements.txt`.
9. **Reviewing:** review a teammate's PR within 24 hours. Check that it runs and respects sections 2 and 3.

---

## 5. Order of work: who waits for whom

```
Jana: data/preprocess ──┬──> Jana: sentiment ─────────┐
   (ONLY hard blocker)  ├──> Habiba: topics/keywords ─┼──> Nada: competitors (real) ──> Nada: dashboard (real data)
                        └──> Habiba: intent ──────────┘
Nada: dashboard shell + competitor code on MOCK results  (starts day 1, waits for nobody)
```

- **The one hard blocker is the processed data.** Jana delivers it first, by **16 Dec**. `src/mi/data/preprocess.py` is already written, so it only needs to be run and checked.
- **Nobody sits idle meanwhile.** From day 1 everyone develops on `data/sample/sample.csv`. Nada builds the dashboard and competitor code on **mock** result files that follow section 3 exactly. Once the real files exist, it just works.
- **The competitor analysis** needs the real sentiment + topic results (and intent if ready) from **24 Dec**.
- **The report and slides** need the final metrics, from **30 Dec**.

---

## 6. Timeline

| By | Milestone | Who |
|---|---|---|
| **16 Dec** | Dataset downloaded, cleaned, split; `sample.csv` committed; EDA notebook | Jana (others: Kaggle setup + read EDA) |
| **20 Dec** | BiLSTM baseline + metrics · first topics · intent hand-labels (~300) · dashboard shell on mocks | all |
| **24 Dec** | DistilBERT + metrics · final topics & keywords · zero-shot intent + metrics · all `results/` files real | Jana, Habiba |
| **30 Dec** | Competitor insights, pain points, opportunities · dashboard on real data · integration done | Nada (+ all for fixes) |
| **4 Jan** | Report, slides, tests passing, README run-through on a clean clone | all |
| **6 Jan** | Rehearse presentation, final fixes, freeze `main` | all |
| **7 Jan** | **Submit** | Jana |

---

## 7. Documentation & presentation

- Each member writes **their own section** of the report (`docs/`) and their own slides: method, dataset use, results, confusion matrices.
- Jana merges the final report. Nada owns the live demo (the dashboard).
- **Plagiarism means zero marks.** Write everything in our own words, and cite every dataset, paper, pre-trained model and tutorial we use.

---

## 8. Communication

- Blocked or a bug in someone else's part → open a **GitHub Issue** and tag the owner.
- Weekly sync (time agreed by the team) plus a short daily "what I did / what's next" message in the group chat.
- If you'll miss a milestone, say so **as early as you know**, not on the day.

---

**Agreed:** ☐ Jana ☐ Habiba ☐ Nada  (tick in your first PR)
