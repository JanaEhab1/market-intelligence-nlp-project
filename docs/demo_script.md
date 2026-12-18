# Live demo script (Nada)

About **6–8 minutes**. The demo shows the dashboard on the real results; the models were evaluated before, so nothing is trained live.

## Before the presentation (the day before, and again 30 min before)

```bash
git checkout main && git pull
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest -q          # everything must pass
.venv\Scripts\streamlit.exe run src/mi/dashboard/app.py
```

Checklist:
- [ ] `data/processed/clean.csv` exists (else the dashboard falls back to the 999 sample reviews).
- [ ] `models/sentiment_rnn.pt` exists (for *Try it*; it is not in git: copy it from the Colab download).
- [ ] The sidebar switch **"Use mock data" is off**, and the sidebar names `clean.csv` as the source.
- [ ] Click **Try it → Run the zero-shot model** once, so the 1.6 GB model is loaded and cached before the audience watches (the first load takes about a minute).
- [ ] Browser zoom ~125% so the back of the room can read it; close other tabs.
- [ ] **Backup:** screenshots of every page in `reports/figures/` (or on a USB stick), in case the laptop or Wi-Fi fails.

## The demo, page by page

### 1. Overview (1 min)
- "146,675 real Amazon reviews of unlocked phones from 22 brands, after removing duplicates."
- Point at the sentiment share per brand: "Every review got a sentiment from Jana's BiLSTM. Here you see which brands have the most negative reviews."

### 2. Brand view (1.5 min)
- Pick a well-known brand (e.g. Samsung, then BLU for contrast).
- **Pain points:** "These are the topics of this brand's negative reviews, from Habiba's BERTopic model."
- **What reviewers want:** "This is my zero-shot intent model: how many reviews are complaints, praise, suggestions or comparisons."
- **Keywords:** "Jana's keywords sum up what customers like and dislike."

### 3. Competitors (1 min)
- "Where each brand loses: the share of negative reviews per topic, brand against brand."
- "Opportunities: the topics with the most complaints across all brands; a manufacturer that fixes these wins customers."

### 4. Intent (1 min): my Transformer
- "The model is `facebook/bart-large-mnli`. It was never trained on our labels. For every review it asks: does this review imply 'The customer is writing a complaint about a problem with the phone'? The same for praise, suggestion and comparison."
- "I hand-labelled 250 reviews: 50 to choose the settings, 200 only for testing."
- "My first version reached 62.5% accuracy. It forced the four scores to add up to one, so it could never say 'nothing fits', and it called many complaints comparisons. The second version scores each intent on its own: 71% accuracy, macro-F1 from 0.31 to 0.40."

### 5. Model results (1.5 min): my RNN
- "All four sentiment models are trained and tested on exactly the same split: 117,340 training and 29,335 test reviews."
- "My RNN: 79.3% accuracy, macro-F1 0.682. It beats the HMM (0.639) but is below the gated models, the BiLSTM (0.694) and the GRU (0.705). That's expected: a plain RNN has no gates, so it forgets the start of long reviews. I average all hidden states instead of using only the last one, which keeps the gap small."
- Point at the RNN confusion matrix: "It finds the most neutral reviews of all models, but it also predicts neutral too often. Neutral three-star reviews are the hardest class for every model."
- "We report macro-F1 because only 9% of reviews are neutral: accuracy alone would hide that."

### 6. Try it (1 min): live
Type, for example:
1. `The screen is great but the battery dies before lunch.` → sentiment, then click the zero-shot button → complaint.
2. `Much better than my old Galaxy, the camera is amazing!` → positive, intent praise or comparison.
3. `Gift for my dad.` → intent other.

"Both use exactly the saved models and settings, so what you see is the evaluated model."

## If something goes wrong
- **Dashboard won't start:** check you're in the venv; run `pytest -q tests/test_dashboard.py`. Otherwise show the backup screenshots.
- **Zero-shot is slow:** it's 400 million parameters on a CPU; say so and show the RNN result while it loads.
- **A page says "not available yet":** a results file is missing: `git pull` on `main`. In the worst case, switch on mock data and say clearly that the numbers are fake.

## Likely questions
- *Why zero-shot and not a trained classifier?* There are no intent labels in the dataset; 250 hand labels are enough to evaluate a model but far too few to train one.
- *Isn't 71% low?* The biggest error is 30 complaints read as praise: mixed reviews like "Nice phone, but volume is low.", which we labelled by their dominant intent; the model finds every praise and is 98% precise when it says complaint. Suggestion and comparison have only one test review each, so macro-F1 is very uncertain.
- *Did you look at the test set while tuning?* The settings were chosen on the 50 dev reviews only. The v1 test errors did guide what to try for v2, which we state in the report.
- *Why is the RNN worse than the LSTM?* No gates: vanishing gradients over long sequences (Bengio et al., 1994). We used gradient clipping against exploding gradients and mean pooling against forgetting.
- *How do the modules work together?* They never import each other; they exchange files in `results/`, keyed by `review_id`, in fixed formats. That's why the dashboard could be built on mock files first.
