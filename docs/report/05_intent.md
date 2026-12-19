# 5. Intent classification

## 5.1 Task

Sentiment tells us *how* a customer feels; intent tells us *what the review is for*. For market intelligence the most useful intent is the complaint, because it points to a problem a manufacturer can fix. We use five intents (`INTENT_LABELS` in `src/mi/common/schemas.py`):

**Table 5.1** Intent labels.

| Label | Meaning | Example |
|---|---|---|
| complaint | reports a problem, defect or disappointment | "Stopped charging after two weeks." |
| praise | mainly says what is good about the phone | "Love it, fast and the camera is great." |
| suggestion | wishes for or recommends a missing feature or change | "Good phone, but they should add an SD card slot." |
| comparison | mainly compares with another phone or brand | "Much better than my old Galaxy S5." |
| other | none of the above: shipping note, off-topic, too short to tell | "Gift for my dad." |

The dataset has no intent labels, and labelling enough reviews to train a model was not possible within the project. We therefore use a **zero-shot** Transformer, a model that is not trained on our labels at all, and use a small set of hand labels only to tune two settings and to measure its quality.

## 5.2 Hand-labelled reviews

Nada labelled 250 reviews drawn at random (seed 42) from `data/sample/sample.csv`. Habiba labelled the **same** 250 reviews with an aspect (Chapter 4), so the two label sets can be compared. Each review gets one label: the **dominant** intent. If praise and complaint are equally strong, the review counts as a complaint, because complaints are the actionable signal. Reviews where the label was unclear were first marked and then decided in a second pass.

**Table 5.2** Hand labels (250 reviews).

| | complaint | praise | other | comparison | suggestion |
|---|---|---|---|---|---|
| Reviews | 169 | 65 | 11 | 3 | 2 |

Complaints are 68% of the labels. This is higher than in the whole dataset because `sample.csv`, a fixed sample of 999 reviews made for development and labelling, contains the same number (333) of negative, neutral and positive reviews, and almost all negative and many neutral reviews are complaints. Suggestions and comparisons are rare: customers rarely write a review mainly to compare phones or to suggest a feature.

The 250 reviews are split at random (seed 42) into **50 dev reviews**, used to choose the settings, and **200 test reviews**, used only for the final evaluation. The dev set contains 34 complaints, 12 praise, 2 comparisons, 1 suggestion and 1 other; the test set 135, 53, 1, 1 and 10.

**Intent and aspect.** Table 5.3 crosses the intent labels with Habiba's aspect labels. The most frequent complaint topics are durability (32 complaints), performance (29) and delivery or seller problems (23), followed by battery (19). Praise is mostly general ("other", 34 of 65) or about delivery and condition (12).

**Table 5.3** Hand-labelled intent × aspect (250 reviews).

| Intent | battery | camera | delivery / seller | durability | performance | price | screen | other | Total |
|---|---|---|---|---|---|---|---|---|---|
| complaint | 19 | 2 | 23 | 32 | 29 | 0 | 9 | 55 | 169 |
| praise | 1 | 5 | 12 | 4 | 2 | 6 | 1 | 34 | 65 |
| other | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 9 | 11 |
| comparison | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 2 | 3 |
| suggestion | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 2 |

## 5.3 Method: zero-shot classification with natural-language inference

Natural-language inference (NLI) is the task of deciding whether a *premise* implies a *hypothesis*. BART [Lewis et al., 2020] is a Transformer encoder-decoder; the model `facebook/bart-large-mnli` [Hugging Face, n.d.] is BART-large fine-tuned on the MultiNLI corpus [Williams et al., 2018] of 433,000 sentence pairs. Yin et al. [2019] showed that such a model can classify text into labels it has never seen: the text is the premise, and each label is turned into a hypothesis such as "The customer is writing a complaint about a problem with the phone." The probability that the premise *entails* the hypothesis is the score of that label. We use the Hugging Face `zero-shot-classification` pipeline [Wolf et al., 2020] in `src/mi/intent/classify.py`.

Four intents have a description that is inserted into a hypothesis template. `other` has no description: a review is `other` when no intent scores above a threshold. Reviews are cut at 1,000 characters (about 200 words, beyond the 95th percentile of review length).

The settings are chosen on the 50 dev reviews by macro-F1, and the model is then evaluated once on the 200 test reviews with `mi.common.evaluation.evaluate`, like every model in the project.

## 5.4 First version and its problems

The first version (v1) scored the four intents **together**: the pipeline turned the four entailment scores into a softmax, so they summed to 1. The dev set chose the template "This text expresses {}." and an `other` threshold of 0.0. On the test set v1 reached an accuracy of 62.5% and a macro-F1 of 0.313. Its predictions showed two problems:

- **`other` was never predicted.** With four scores that sum to 1, the best score is always at least 0.25, so a threshold cannot separate "nothing is expressed" from "one intent is expressed". On the dev set, with only one `other` review, a threshold of 0.0 scored best.
- **Complaints leaked into the rare intents.** 25 of the 135 test complaints were predicted as comparison and 16 as suggestion. A complaint that mentions an earlier phone ("my old one lasted longer") was enough for the comparison hypothesis to win. On all reviews v1 predicted comparison for 16.7% and suggestion for 7.6%, far above the 1.2% and 0.8% in the hand labels.

## 5.5 Second version

The second version (v2) changes three things, all motivated by these errors and tuned on the dev set only:

1. **Each intent is scored on its own** (`multi_label=True`): the score of an intent is its own probability of entailment against contradiction, independent of the other intents. A review that expresses no intent now gets low scores for all four, so the `other` threshold works.
2. **Stricter descriptions** for the rare intents, closer to the labelling rules: comparison is "mainly a comparison between this phone and a different phone or brand", suggestion is "a suggestion for how the phone should be changed or improved". Complaint ("a complaint about a problem with the phone") and praise ("praise for a good phone") are unchanged.
3. **A rare-intent threshold.** Comparison and suggestion are only chosen if their score is at least this threshold; otherwise the stronger of complaint and praise wins. This mirrors the "dominant intent" rule of the hand labelling.

The grid contains 3 templates × 6 `other` thresholds × 6 rare-intent thresholds. The best dev setting (macro-F1 0.520, accuracy 80%) is the template "The customer is writing {}." with an `other` threshold of 0.5 and a rare-intent threshold of 0.0, which means the rare-intent rule is **not** used: with only three rare reviews in the dev set, it found no evidence for it. The improvement therefore comes from the independent scoring and the new descriptions. The settings are saved in `results/intent_zeroshot_settings.json`.

**A note on honesty.** The v1 test results were seen before v2 was designed, so the test set is not completely untouched for v2: its errors guided which changes to try. All settings of v2 were still chosen on the dev set alone, and the changes are general rather than fitted to single test reviews. The v2 test score may nevertheless be slightly optimistic.

## 5.6 Results

**Table 5.4** Zero-shot intent on the 200 test reviews.

| Version | Accuracy | Macro-F1 | `other` predicted | comparison predicted | suggestion predicted |
|---|---|---|---|---|---|
| v1 | 0.625 | 0.313 | 0% | 16.5% | 9.5% |
| **v2** | **0.710** | **0.402** | 7.5% | 3.5% | 1.5% |
| Hand labels | | | 5.0% | 0.5% | 0.5% |

**Table 5.5** v2 results per class (test set).

| Class | Precision | Recall | F1 | Reviews |
|---|---|---|---|---|
| Complaint | 0.977 | 0.630 | 0.766 | 135 |
| Praise | 0.602 | 1.000 | 0.752 | 53 |
| Suggestion | 0.000 | 0.000 | 0.000 | 1 |
| Comparison | 0.143 | 1.000 | 0.250 | 1 |
| Other | 0.200 | 0.300 | 0.240 | 10 |
| **Macro average** | | | **0.402** | 200 |

![Figure 5.1](../../reports/figures/cm_intent_zeroshot.png)

**Figure 5.1** Confusion matrix of the zero-shot intent model v2 (test set, 200 reviews).

The model finds every praise review (recall 100%), and when it predicts a complaint it is almost always right (precision 97.7%). Its main error is the opposite direction: **30 of the 135 complaints are predicted as praise**. Almost all of them are mixed reviews that start with praise and then report a problem, such as "Nice phone, but volume is low." or "Front screen is perfect, Lots of scratches on the back an home botton does NOT work. Other then that phone works well." (23 of the 30 have three stars). By the dominant-intent rule they are complaints, but the NLI model sees the positive statement and accepts the praise hypothesis. Twelve complaints are predicted as `other`. These are mostly short, factual reports of a defect without emotional words, such as "The speaker was broken" or "The mic doesn't work", which the model does not read as "a complaint". Of the 10 `other` reviews, 3 are found.

The macro-F1 is held down by the two rare intents. With one test review each, their F1 can only be 0 or a value based on one example, so the macro average is very uncertain. The accuracy and the F1 of complaint and praise, which cover 94% of the test reviews, are more reliable measures of the model's quality.

## 5.7 Intent of all reviews

The model labelled all 146,675 reviews on a Kaggle T4 GPU (`notebooks/zeroshot_kaggle.ipynb`) with the v2 settings. The notebook rebuilds the clean data with the project's own `mi.data.preprocess`, so the review ids are the same as in every other result file. The result, `results/intent_predictions.csv`, contains the review id, the intent and the model's confidence, and is used by the competitor analysis and the dashboard (Chapter 7).

**Table 5.6** Predicted intent of all reviews, by sentiment (share of each row).

| Sentiment (stars) | Reviews | complaint | praise | other | suggestion | comparison |
|---|---|---|---|---|---|---|
| Negative (1–2) | 39,571 | 81.9% | 5.9% | 8.0% | 2.0% | 2.2% |
| Neutral (3) | 12,965 | 46.1% | 39.1% | 8.4% | 3.6% | 2.9% |
| Positive (4–5) | 94,139 | 3.5% | 92.6% | 2.6% | 0.8% | 0.5% |
| **All reviews** | **146,675** | **28.4%** | **64.5%** | **4.6%** | **1.4%** | **1.2%** |

Over all reviews, 28.4% are complaints and 64.5% praise. The rare intents stay rare (suggestion 1.4%, comparison 1.2%); v1 had predicted 7.6% and 16.7%. The intents agree well with the stars, which the model never sees: 82% of the negative reviews are complaints and 93% of the positive reviews are praise.

**Comparison with the hand labels.** The shares cannot be compared with Table 5.2 directly, because the hand-labelled sample contains as many negative as positive reviews. Weighting the hand-label shares of each sentiment class by its share in the whole dataset gives an expected 40% complaints and 56% praise. The model predicts 28% and 65%. This matches the main error found on the test set: mixed reviews, especially three-star reviews, are labelled praise when the labeller saw a complaint. In the hand labels, 81% of the neutral reviews are complaints; the model gives 46%. **The complaint share in Table 5.6 is therefore a lower bound.** The model is most uncertain on the rare intents: the median confidence is 0.98 for complaints and 1.00 for praise, but 0.80 for suggestion, 0.74 for comparison and 0.69 for other.

**Brands.** The six largest brands have very similar intent profiles: complaints range from 27.0% (Nokia) to 32.9% (BlackBerry), with Samsung 27.2%, Apple 28.8%, LG 28.8% and BLU 29.6%. The competitor analysis (Chapter 7) looks at these differences in more detail.

## 5.8 Limitations

- **Few labels.** 250 hand labels are enough to compare versions and to estimate the accuracy, but too few for the rare intents: suggestion and comparison have only five examples in total.
- **One labeller.** The intent labels were made by one person. A second labeller for part of the reviews would allow measuring how consistent the labels are.
- **Mixed reviews.** Many reviews contain both praise and complaints. The model picks the most strongly entailed intent, which is not always the dominant one in the labeller's sense.
- **No training on our data.** The model never sees our labels. Fine-tuning a Transformer on labelled reviews would probably be more accurate, but would need many more labels.
