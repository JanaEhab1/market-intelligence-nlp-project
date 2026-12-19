# 2. Dataset

## 2.1 Source

We use the *Amazon Reviews: Unlocked Mobile Phones* dataset published by PromptCloud on Kaggle [PromptCloud]. It contains 413,840 reviews of 4,410 unlocked phones sold on Amazon. Each row has the product name, brand, price, star rating (1 to 5), review text and the number of helpful votes. The data is downloaded with the Kaggle API (`scripts/download_data.py`) so that every team member works with an identical copy.

## 2.2 Cleaning

The raw data needed several cleaning steps, implemented in `src/mi/data/preprocess.py`. Table 2.1 shows how many reviews remain after each step.

**Table 2.1** Effect of each cleaning step.

| Step | Reviews left |
|---|---|
| Raw data | 413,840 |
| Remove rows without review text, rating or brand | 405,728 |
| Remove reviews shorter than 5 characters | 394,903 |
| Keep each review text only once | 158,136 |
| Keep brands with at least 500 reviews | **146,675** |

**Brands.** 65,171 rows had no brand. When the first word of the product name is a known brand ("Apple iPhone 6 ..."), we take the brand from there, which recovers all but 8,042 of them. Different spellings of the same brand are merged, for example "LG Electronics" into "LG" and "Samsung Korea Ltd" into "Samsung".

**Duplicate reviews.** This was the most important step. Amazon shows the same review on every colour and storage version of a phone, so the dataset contains each such review many times: 236,767 rows (60%) were copies. If they are kept, the same review ends up in both the training and the test set, and a model is tested partly on reviews it has already seen. Before this step, 64% of the test reviews also appeared in the training set. We therefore keep each review text once.

**Small brands.** Brands with fewer than 500 reviews are dropped, because too few reviews do not allow a fair comparison between brands. This leaves 22 brands.

**Text.** For each review we keep the original text (`review_text`, used by the Transformer models) and a cleaned version (`review_clean`: lower case, without URLs and unusual symbols), which is used by the RNN, LSTM, GRU and HMM models.

## 2.3 Labels and split

The dataset has no sentiment labels, so we derive them from the star rating: 1 to 2 stars are **negative**, 3 stars **neutral** and 4 to 5 stars **positive**. The data is split into 80% training data (117,340 reviews) and 20% test data (29,335 reviews). The split is stratified on the sentiment label with a fixed random seed (42), so both parts have the same class proportions and the split is reproducible. Models that need a validation set for tuning or early stopping take it from the training data; the test set is used only for evaluation, never to choose a setting.

## 2.4 Exploratory analysis

The exploratory analysis is in `notebooks/eda.ipynb`.

**Class balance.** The classes are strongly imbalanced (Figure 2.1): 64.2% of the reviews are positive, 27.0% negative and only 8.8% neutral. A model that always predicts "positive" would already reach 64% accuracy, so accuracy alone is misleading. We therefore also report the **macro-F1** score, the average F1 over the three classes, in which the small neutral class counts as much as the others. The training and test sets have exactly the same proportions.

![Figure 2.1](../../reports/figures/eda_class_balance.png)

**Figure 2.1** Share of reviews per sentiment class.

**Review length.** Most reviews are short (Figure 2.2). The median review has 25 words and 95% have fewer than 177 words, but a few are several thousand words long. This guided the choice of a maximum input length of 200 tokens for the neural models. Negative and neutral reviews are longer than positive ones (median 32 words against 22): satisfied customers often write only a few words such as "great phone", while unhappy customers explain what went wrong.

![Figure 2.2](../../reports/figures/eda_review_length.png)

**Figure 2.2** Distribution of review length in words (reviews longer than 300 words are counted at 300).

**Brands.** The reviews are unevenly spread over the brands (Figure 2.3). Samsung (36,142 reviews), Apple, BLU and LG together account for 59% of the data, while eight brands have fewer than 1,000 reviews.

![Figure 2.3](../../reports/figures/eda_reviews_per_brand.png)

**Figure 2.3** Number of reviews per brand.

**Ratings per brand.** The average rating over all reviews is 3.66 stars. It ranges from 2.95 for CNPGD to 4.28 for OtterBox (Figure 2.4), and the share of negative reviews ranges from about 12% to over 40% (Figure 2.5). These differences are what the later sections try to explain.

![Figure 2.4](../../reports/figures/eda_rating_per_brand.png)

**Figure 2.4** Average star rating per brand.

![Figure 2.5](../../reports/figures/eda_sentiment_mix.png)

**Figure 2.5** Share of negative, neutral and positive reviews per brand.

Table 2.2 summarises the findings and how they shaped the models.

**Table 2.2** Findings of the exploratory analysis.

| Finding | Consequence |
|---|---|
| Classes are imbalanced (64 / 27 / 9%) | Report macro-F1; use class weights in training |
| Train and test have the same class mix | Stratified split with a fixed seed |
| 95% of reviews have fewer than 177 words | Cut inputs at 200 tokens |
| Four brands hold most of the reviews | Compare small brands with care |
| Ratings differ clearly between brands | Basis for the competitor analysis |
