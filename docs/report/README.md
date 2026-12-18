# Report sections

Each section is one Markdown file. Jana merges them into the final Word/PDF report by 4 January.

| File | Section | Writer | Status |
|---|---|---|---|
| `01_introduction.md` | 1. Introduction | Jana | written |
| `02_dataset.md` | 2. Dataset | Jana | written |
| `03_sentiment.md` | 3. Sentiment (LSTM, HMM, comparison) | Jana | written |
| `03_sentiment.md` §3.5 + rows in Table 3.5 | GRU | Habiba | written (§3.5.1) |
| `03_sentiment.md` §3.5 + rows in Table 3.5 | RNN | Nada | written (§3.5.2) |
| `04_topics.md` | 4. Topics | Habiba | to do |
| `05_intent.md` | 5. Intent | Nada | written; §5.7 (shares over all reviews) waits for `intent_predictions.csv` |
| `06_keywords.md` | 6. Keywords | Jana | written |
| `07_competitors_dashboard.md` | 7. Competitor analysis and dashboard | Habiba (§7.1), Nada (§7.2) | §7.2 dashboard written; §7.1 to do; screenshots to add |
| `08_conclusion.md` | 8. Conclusion | all | to do |
| `references.md` | References | everyone adds theirs | started |

## Conventions
- Number tables and figures by section: Table 3.2, Figure 2.1.
- Put figures in `reports/figures/` and link them as `../../reports/figures/<name>.png`.
- Cite as [Author, year] and add the full reference to `references.md`, in alphabetical order.
- Give numbers from `results/metrics_*.json`, so the report matches the code.
