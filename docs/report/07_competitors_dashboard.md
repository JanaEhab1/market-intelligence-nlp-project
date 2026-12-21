# 7. Competitor analysis and dashboard

## 7.1 Competitor analysis

### 7.1.1 Goal

The previous sections each answer one question about a single review: how the customer feels (Section 3), what the review is about (Section 4) and why it was written (Section 5). A company, however, wants to know how its brand compares with its competitors. The competitor analysis combines the outputs of the other modules to answer four questions for each of the 22 brands:

1. How many of its reviews are positive and how many are negative?
2. What are its main **pain points**, the aspects that cause most of its negative reviews?
3. On which aspects is it **stronger or weaker** than the other brands?
4. Which aspects are **opportunities**: problems that customers of all brands complain about, so that a brand that solves them could win customers from everyone?

### 7.1.2 Method

The analysis (`src/mi/competitors/analysis.py`) does not train a model. It joins the result files of the other modules by `review_id`, following the project's rule that modules exchange only files, so it never runs their code:

- the brand and the star rating from the cleaned data (`clean.csv`),
- the predicted sentiment from the BiLSTM (`sentiment_predictions.csv`, Section 3.7),
- the aspect of each review from BERTopic (`topics.csv`, Section 4): battery, camera, screen, price, performance, delivery/seller, durability or other,
- the intent of each review from the zero-shot Transformer (`intent_predictions.csv`, Section 5), used only to count suggestions.

All 146,675 reviews have a sentiment, an aspect and an intent. Reviews with the aspect "other" (31.1%) are counted in the brand totals, but they are never used as a pain point, strength or opportunity, because they do not say what the customer is talking about.

**Brand summary.** For each brand we compute the share of positive and negative reviews, the average star rating, and the three aspects with the most negative reviews (its pain points). The result is `results/competitor_summary.csv`, which the dashboard reads (Section 7.2).

**Strengths and weaknesses.** Large brands have more negative reviews on every aspect simply because they have more reviews, so counts cannot be compared across brands. Instead, for every brand and aspect we compare the *rate* of negative reviews with the rate of all **other** brands together:

> gap = % negative reviews of the brand on the aspect − % negative reviews of all other brands on the same aspect

The gap is measured in percentage points. A positive gap means that the brand's customers complain about this aspect more often than the customers of its competitors (a weakness), and a negative gap that they complain less often (a strength). The brand itself is left out of the comparison group, so that Samsung, which has a quarter of all reviews, is not compared largely with itself. A brand–aspect pair is compared only if it has at least 30 reviews; this holds for 138 of the 154 pairs. For each brand, the aspect with the largest positive gap is reported as its biggest weakness and the one with the most negative gap as its biggest strength.

**Opportunities.** For each aspect we count the negative reviews over all brands and the number of brands that have it among their three pain points. An aspect with many complaints across many brands is a problem the whole market has not solved. We also count the reviews with the intent "suggestion", in which customers say what they would like to see changed.

### 7.1.3 Check of the sentiment input

The brand shares are based on *predicted* sentiment, so we checked them against the star ratings, which are known for every review. Across the 22 brands, the share of negative reviews from the predictions and from the stars has a correlation of 0.988, and the largest difference for any brand is 4.7 percentage points (Kyocera). The predictions give a slightly higher negative share than the stars for 21 of the 22 brands (on average 1.8 points), but the order of the brands is almost the same. The predictions are therefore reliable enough to compare brands. In practice the star ratings would not be available for new text, such as posts on social media, which is why the analysis uses the model's predictions.

### 7.1.4 Results

**Brands overall.** Figure 7.1 and Table 7.1 compare the brands. Over all brands, 61.0% of the reviews are predicted positive, 29.1% negative and 9.9% neutral. OtterBox (78.4% positive), Huawei (72.0%) and Alcatel (69.7%) have the most satisfied customers. CNPGD, Lenovo and Star have the highest shares of negative reviews (above 40%). The four largest brands, Samsung, Apple, BLU and LG, which together have 59.3% of the reviews, lie close together, between 28% and 31% negative.

![Figure 7.1](../../reports/figures/competitors_sentiment.png)

**Figure 7.1** Share of negative, neutral and positive reviews per brand (predicted sentiment), sorted by the share of positive reviews. The number of reviews is given in brackets.

**Table 7.1** Brand summary (`results/competitor_summary.csv`), sorted by number of reviews.

| Brand | Reviews | % positive | % negative | Avg. stars | Top pain points |
|---|---|---|---|---|---|
| Samsung | 36,142 | 62.7 | 28.0 | 3.73 | durability; delivery / seller; battery |
| Apple | 18,431 | 61.4 | 31.1 | 3.66 | durability; delivery / seller; battery |
| BLU | 16,901 | 59.9 | 28.3 | 3.59 | durability; battery; performance |
| LG | 15,442 | 60.7 | 28.8 | 3.65 | durability; delivery / seller; battery |
| BlackBerry | 9,598 | 55.6 | 35.8 | 3.42 | delivery / seller; durability; screen |
| Nokia | 9,354 | 61.9 | 27.5 | 3.70 | durability; delivery / seller; battery |
| Motorola | 8,365 | 57.1 | 32.0 | 3.54 | durability; delivery / seller; battery |
| HTC | 8,297 | 51.7 | 37.7 | 3.29 | durability; delivery / seller; battery |
| OtterBox | 5,965 | 78.4 | 13.4 | 4.28 | durability; delivery / seller; price |
| Sony | 5,522 | 62.9 | 26.6 | 3.73 | durability; battery; camera |
| Huawei | 2,407 | 72.0 | 19.2 | 4.04 | durability; performance; delivery / seller |
| ASUS | 1,869 | 66.1 | 24.0 | 3.85 | durability; performance; price |
| Posh Mobile | 1,616 | 56.6 | 30.3 | 3.53 | durability; battery; performance |
| Alcatel | 1,156 | 69.7 | 20.7 | 3.98 | durability; performance; screen |
| CNPGD | 944 | 40.0 | 41.3 | 2.95 | durability; delivery / seller; price |
| Pantech | 909 | 63.3 | 24.5 | 3.74 | durability; battery; delivery / seller |
| ZTE | 818 | 65.5 | 24.0 | 3.83 | durability; battery; delivery / seller |
| Star | 755 | 45.2 | 40.3 | 3.15 | durability; delivery / seller; camera |
| Lenovo | 576 | 47.6 | 42.0 | 3.09 | durability; performance; delivery / seller |
| Casio | 566 | 47.2 | 39.4 | 3.24 | durability; battery; delivery / seller |
| Verykool | 526 | 58.4 | 29.1 | 3.49 | durability; battery; camera |
| Kyocera | 516 | 62.2 | 26.9 | 3.75 | durability; performance; battery |

**Pain points and opportunities.** Durability is the first pain point of 21 of the 22 brands and among the top three of all 22 (Table 7.2, Figure 7.2). It covers phones that break or stop working after some time, and it accounts for 39.9% of all negative reviews with a specific aspect. Delivery and seller problems (18.5%), which in this dataset include phones that arrive used, damaged or not as described, and battery problems (16.1%) follow. Battery has the highest *rate* of complaints: almost half (49.3%) of all battery reviews are negative. Price, on the other hand, is rarely a complaint: only 10.4% of the reviews about price are negative, since most of them praise the value for money.

For a phone maker or seller, these three aspects are the main opportunities: phones that last, honest descriptions and careful delivery (especially for refurbished phones), and a battery that lasts. Most competitors are criticised for them, so improving on them is a way to stand out. Price and camera, in contrast, are areas where most customers are already satisfied.

**Table 7.2** Aspects over all brands (`results/competitor_opportunities.csv`).

| Aspect | Negative reviews | % of the aspect's reviews that are negative | Brands with it in their top 3 pain points | Suggestions |
|---|---|---|---|---|
| durability | 11,490 | 40.8 | 22 | 374 |
| delivery / seller | 5,336 | 28.5 | 15 | 146 |
| battery | 4,627 | 49.3 | 14 | 103 |
| performance | 2,827 | 22.9 | 7 | 148 |
| price | 1,835 | 10.4 | 3 | 192 |
| camera | 1,724 | 16.1 | 3 | 139 |
| screen | 965 | 23.2 | 2 | 85 |

Suggestions are rare: 2,006 of all reviews (1.4%), of which 1,187 are about a specific aspect. Durability has the most (374), but mainly because it has the most reviews. Relative to its number of reviews, the screen has the highest share of suggestions (2.0%, against 0.8% to 1.3% for the other aspects). These counts are only a rough indication (Section 7.1.5), so the opportunities above are based on the negative reviews.

![Figure 7.2](../../reports/figures/competitors_opportunities.png)

**Figure 7.2** Negative reviews per aspect over all brands, and for how many of the 22 brands the aspect is one of the three main pain points.

**Strengths and weaknesses.** A pain point is not always a weakness: durability is Samsung's largest pain point, but Samsung's durability reviews are 3 points *less* often negative than those of its competitors. Figure 7.3 therefore shows the gap for every brand and aspect, and Table 7.3 the biggest strength and weakness of the eight largest brands. Some examples:

- **LG** is clearly better than its competitors on battery (34.6% negative against 51.6%), but worse on the screen (+13 points).
- **BlackBerry**'s biggest weakness is delivery and sellers (48.7% negative against 26.4%), which is also its first pain point. This may be related to the way its phones were sold on Amazon, for example as older or refurbished models; the data alone cannot show the reason.
- **Apple** is better than average on durability (−7 points), but its screen reviews are negative much more often than those of other brands (+32 points). This gap is based on only 108 screen reviews and is less certain than the others.
- **HTC** is worse than its competitors on every aspect that could be compared, which fits its high overall share of negative reviews (37.7%).
- Among the smaller brands, **Huawei** stands out on battery (14.5% negative against 49.9%, −35 points) and **OtterBox**, which mainly sells protective cases, on durability (−23 points).

![Figure 7.3](../../reports/figures/competitors_aspect_gap.png)

**Figure 7.3** How much more (red) or less (blue) often each brand's reviews on an aspect are negative than the reviews of all other brands, in percentage points. Brands are sorted by number of reviews. Empty cells have fewer than 30 reviews.

**Table 7.3** Biggest strength and weakness of the eight largest brands (`results/competitor_aspects.csv`). In brackets: % negative for the brand against % negative for all other brands.

| Brand | Biggest strength | Biggest weakness |
|---|---|---|
| Samsung | screen (17.3 vs 25.4, −8.1) | battery (51.8 vs 48.7, +3.1) |
| Apple | durability (35.1 vs 41.8, −6.7) | screen (54.6 vs 22.4, +32.2) |
| BLU | screen (17.2 vs 24.5, −7.3) | battery (55.7 vs 48.0, +7.7) |
| LG | battery (34.6 vs 51.6, −17.0) | screen (35.5 vs 22.4, +13.1) |
| BlackBerry | performance (21.5 vs 23.0, −1.5) | delivery / seller (48.7 vs 26.4, +22.3) |
| Nokia | performance (14.1 vs 23.9, −9.8) | delivery / seller (35.9 vs 28.1, +7.8) |
| Motorola | camera (13.8 vs 16.3, −2.5) | screen (32.7 vs 23.0, +9.7) |
| HTC | – (worse on every aspect) | screen (36.8 vs 22.8, +14.0) |

### 7.1.5 Limitations

- **Aspect errors.** The aspects come from BERTopic, which assigns the correct aspect to 45.5% of the labelled test reviews (Section 4). Individual reviews are therefore often assigned to the wrong aspect, and the results per brand and aspect should be read as tendencies, not exact numbers. Large differences based on many reviews, such as LG's battery or BlackBerry's delivery problems, are more trustworthy than small ones or those based on few reviews.
- **One aspect per review.** Each review gets only its dominant aspect, so a review that complains about both the battery and the screen counts for only one of them.
- **Products differ.** Not all brands sell comparable products: OtterBox mainly sells cases and CNPGD smart watches (Section 6.3), and some brands sell mostly older or refurbished phones. Their results are not directly comparable with those of phone makers such as Samsung.
- **Uncertain suggestions.** The intent model could not be properly tested on suggestions: the 200 test reviews contain only one, and the model missed it (Section 5.6). The suggestion counts in Table 7.2 are therefore not used to rank the opportunities.

## 7.2 Dashboard

### Purpose

The dashboard brings the results of all modules together for a reader who is not a data scientist, such as a product or marketing manager. It answers three questions: *How do customers feel about each brand? What do they complain about? How reliable are these numbers?* It is a web application built with Streamlit [Streamlit] and Altair charts [VanderPlas et al., 2018], in `src/mi/dashboard/`, and is started with:

```bash
streamlit run src/mi/dashboard/app.py
```

### Design: the dashboard reads files

A rule of the project is that the modules never import each other's code. They exchange results through files in `results/`, keyed by `review_id`, in the formats fixed in `RESULT_FILES` in `src/mi/common/schemas.py`. The dashboard follows the same rule: it reads only these files and the cleaned review table, and joins them on `review_id` (`src/mi/dashboard/data.py`). The one exception is the *Try it* page: a newly typed review has no stored result, so this page loads the trained sentiment models committed in `models/` (RNN, BiLSTM, GRU, HMM) and the zero-shot model, and runs the one the user picks.

**Table 7.4** Files read by the dashboard.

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

- **Mock mode.** `python -m mi.dashboard.mock` writes fake files in exactly the same formats, based on the 999 reviews of `sample.csv`. A switch in the sidebar shows the dashboard on these files, with a warning that the numbers are not real. The dashboard was developed on mocks and worked on the real files without changes to the page logic.
- **Missing files are expected.** If a file does not exist yet, the page shows a note naming the missing file instead of failing. Tests (`tests/test_dashboard.py`) render every page both on the mocks and on the real results and fail on any exception.

Large files are read once and cached; the cache is refreshed when a file changes.

### Pages

1. **Overview.** Number of reviews and brands, the sentiment share per brand, and the number of reviews and the average rating per brand.
2. **Brand view.** For one chosen brand: the topics of its negative reviews (pain points), the intent of its reviews, and its positive and negative keywords.
3. **Competitors.** Brands side by side, the share of negative reviews per topic for each brand ("where each brand loses"), and the topics with the most complaints across all brands (opportunities).
4. **Intent.** The share of each intent, the intent mix per brand, intent against sentiment, and the quality of the zero-shot model on the hand-labelled test reviews.
5. **Model results.** The four sentiment models (RNN, BiLSTM, GRU, HMM) in one table with accuracy, macro-F1 and F1 per class, bar charts of macro-F1 and accuracy, and the four confusion matrices; below, the topic and intent models.
6. **Try it.** A text box for a new review. The user picks one of the four sentiment models (RNN, BiLSTM, GRU, HMM), which predicts the sentiment immediately; on request the zero-shot model predicts the intent and shows the score of every intent. These are exactly the saved models and settings, so the demonstration matches the evaluated models. BERTopic is listed but does not run live, because its fitted model was not saved; the page refers to its results in *Brand view*.

Colours follow one fixed scheme on every page: the same colour always means the same sentiment, intent or model, and "other" is always grey.

### The pages on the real data

Figures 7.4 to 7.9 show the six pages on the real results of all 146,675 reviews (mock mode off).

![Figure 7.4](../../reports/figures/dashboard_overview.png)

**Figure 7.4** *Overview*: size of the dataset, and the predicted sentiment of each brand, sorted by the share of positive reviews.

![Figure 7.5](../../reports/figures/dashboard_brand.png)

**Figure 7.5** *Brand view* for Samsung: topics of the negative reviews, intents of all its reviews, and keywords.

![Figure 7.6](../../reports/figures/dashboard_competitors.png)

**Figure 7.6** *Competitors*: the brand summary, the share of negative reviews per brand and topic, and the topics with the most negative reviews. Cells can rest on very few reviews: the darkest one (Casio, screen) is a single review. Figure 7.3 leaves out such cells.

![Figure 7.7](../../reports/figures/dashboard_intent.png)

**Figure 7.7** *Intent*: share of each intent, intent mix per brand, intent against predicted sentiment, and the test results of the zero-shot model.

![Figure 7.8](../../reports/figures/dashboard_models.png)

**Figure 7.8** *Model results*: the four sentiment models on the same 29,335 test reviews, with their confusion matrices.

![Figure 7.9](../../reports/figures/dashboard_try_it.png)

**Figure 7.9** *Try it*: a negative review typed in by hand. The BiLSTM predicts negative, and the zero-shot model predicts complaint, with a score for every intent.
