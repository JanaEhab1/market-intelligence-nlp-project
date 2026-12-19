# Market Intelligence NLP (Project 23)

Course NLP project by **Jana, Habiba and Nada**.

The system reads thousands of Amazon reviews of unlocked mobile phones and turns them into **market insights**:
- what customers think of each brand (**sentiment**);
- what they talk about (**topics** and **keywords**);
- what bothers them (**pain points / intent**);
- how brands compare with their **competitors**.

The results are shown in a Streamlit dashboard.

**Team rules, ownership and timeline:** see [CONTRACT.md](CONTRACT.md).

## Techniques
| Task | Models | Evaluation |
|---|---|---|
| Sentiment (neg / neu / pos) | **RNN**, **LSTM** (BiLSTM), **GRU**, **HMM**, all on the same train/test split | accuracy, macro-F1, confusion matrix |
| Topics / aspects | BERTopic (**Transformer**) | accuracy + confusion matrix on 250 hand-labelled reviews |
| Keywords | KeyBERT-style, with Sentence-BERT embeddings (**Transformer**) | qualitative |
| Intent / pain points | zero-shot **Transformer** | accuracy + confusion matrix on 250 hand-labelled reviews |
| Competitor insights | aggregation of all the above per brand | n/a |

The course requires all five of RNN, LSTM, GRU, HMM and Transformer; who owns which is in [CONTRACT.md](CONTRACT.md) §1.

**Dataset:** [Amazon Reviews: Unlocked Mobile Phones](https://www.kaggle.com/datasets/PromptCloudHQ/amazon-reviews-unlocked-mobile-phones) (PromptCloud, Kaggle). The labels come from the star ratings: 1–2★ negative, 3★ neutral, 4–5★ positive. The data is split 80/20, stratified, with seed 42.

## Setup
```bash
git clone https://github.com/JanaEhab1/market-intelligence-nlp.git
cd market-intelligence-nlp
python -m venv .venv
.venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                  # makes `import mi` work everywhere
```

### Get the data (once per laptop)
1. Make a Kaggle account, then log in from the terminal (with `.venv` activated):
   ```bash
   kaggle auth login
   ```
   This opens the browser, where you click **Allow**. If that doesn't work, go to kaggle.com → profile picture → **Settings** → **API** → **Generate New Token**, and save only the token text in a file named `access_token` in `C:\Users\<you>\.kaggle\` (Mac/Linux: `~/.kaggle/`).
2. **Never commit or share your token** (see CONTRACT.md, section 2).
3. Run:
```bash
python scripts/download_data.py      # -> data/raw/
python -m mi.data.preprocess         # -> data/processed/clean.csv, train.csv, test.csv
```

## Run each stage
```bash
python -m mi.sentiment.lstm
python -m mi.sentiment.hmm
python -m mi.sentiment.gru
python -m mi.sentiment.rnn
python -m mi.sentiment.predict        # sentiment of every review, with the BiLSTM
python -m mi.topics.model
python -m mi.keywords.extract
python -m mi.intent.classify
python -m mi.competitors.analysis
streamlit run src/mi/dashboard/app.py
pytest
```

## Structure
```
configs/        config.yaml: paths, seed, split, label mapping (shared)
data/raw/       Kaggle download                (git-ignored)
data/processed/ clean/train/test CSVs          (git-ignored)
data/sample/    small real sample + hand labels (committed)
scripts/        download_data.py, make_sample.py
src/mi/         common/ data/ sentiment/ topics/ keywords/ intent/ competitors/ dashboard/
notebooks/      <topic>.ipynb
models/         trained weights                (git-ignored)
results/        predictions + metrics: the hand-off files between modules
reports/figures confusion matrices and charts
docs/           report and presentation
tests/          pytest
```
