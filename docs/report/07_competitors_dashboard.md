# 7. Competitor analysis and dashboard

## 7.1 Competitor analysis

*[To be added by Habiba.]*

## 7.2 Dashboard

### Purpose

The dashboard brings the results of all modules together for a reader who is not a data scientist, such as a product or marketing manager. It answers three questions: *How do customers feel about each brand? What do they complain about? How reliable are these numbers?* It is a web application built with Streamlit [Streamlit] and Altair charts [VanderPlas et al., 2018], in `src/mi/dashboard/`, and is started with:

```bash
streamlit run src/mi/dashboard/app.py
```

### Design: the dashboard only reads files

A rule of the team contract (`CONTRACT.md`) is that the modules never import each other's code. They exchange results through files in `results/`, keyed by `review_id`, in the formats fixed in `RESULT_FILES` in `src/mi/common/schemas.py`. The dashboard follows the same rule: it reads only these files and the cleaned review table, and joins them on `review_id` (`src/mi/dashboard/data.py`).

**Table 7.1** Files read by the dashboard.

| File | Made by | Used for |
|---|---|---|
| `data/processed/clean.csv` | Jana (data pipeline) | brand, rating, text of every review |
| `results/sentiment_predictions.csv` | Jana (BiLSTM) | predicted sentiment of every review |
| `results/keywords.json` | Jana | positive and negative keywords per brand |
| `results/topics.csv`, `topic_info.csv` | Habiba (BERTopic) | aspect of every review |
| `results/competitor_summary.csv` | Habiba | brand comparison |
| `results/intent_predictions.csv` | Nada (zero-shot) | intent of every review |
| `results/metrics_*.json` | everyone, via `evaluate()` | accuracy, F1 and confusion matrices |

Two design choices made it possible to build the dashboard before the real results existed and to keep it robust:

- **Mock mode.** `python -m mi.dashboard.mock` writes fake files in exactly the contract formats, based on the 999 reviews of `sample.csv`. A switch in the sidebar shows the dashboard on these files, with a warning that the numbers are not real. The dashboard was developed on mocks and worked on the real files without changes to the page logic.
- **Missing files are expected.** If a file does not exist yet, the page shows a note naming the missing file and its owner instead of failing. Tests (`tests/test_dashboard.py`) render every page both on the mocks and on the real results and fail on any exception.

Large files are read once and cached; the cache is refreshed when a file changes.

### Pages

1. **Overview.** Number of reviews and brands, the sentiment share per brand, and the number of reviews and the average rating per brand.
2. **Brand view.** For one chosen brand: the topics of its negative reviews (pain points), the intent of its reviews, and its positive and negative keywords.
3. **Competitors.** Brands side by side, the share of negative reviews per topic for each brand ("where each brand loses"), and the topics with the most complaints across all brands (opportunities).
4. **Intent.** The share of each intent, the intent mix per brand, intent against sentiment, and the quality of the zero-shot model on the hand-labelled test reviews.
5. **Model results.** The four sentiment models (RNN, BiLSTM, GRU, HMM) in one table with accuracy, macro-F1 and F1 per class, bar charts of macro-F1 and accuracy, and the four confusion matrices; below, the topic and intent models.
6. **Try it.** A text box for a new review: the RNN predicts its sentiment immediately, and on request the zero-shot model predicts its intent and shows the score of every intent. Both use exactly the saved models and settings, so the demonstration matches the evaluated models.

Colours follow one fixed scheme on every page: the same colour always means the same sentiment, intent or model, and "other" is always grey.

*[Screenshots of the pages on the real data to be added before submission.]*
