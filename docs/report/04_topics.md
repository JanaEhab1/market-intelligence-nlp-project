# 4. Topics and aspects

## 4.1 Goal

Sentiment says how customers feel, but not what they are talking about. This module finds the **aspect** of each review: which part of the product or the purchase the review is mainly about. We use eight aspects, agreed in the team and defined in `src/mi/common/schemas.py`:

| Aspect | Covers |
|---|---|
| battery | battery life, charging |
| camera | photos, video |
| screen | display, touch, size, brightness |
| price | value for money, cost |
| performance | speed, lag, apps, software, memory |
| delivery / seller | shipping, packaging, seller, refurbished or used condition |
| durability | breaks, stops working, build quality over time |
| other | no single aspect dominates, or none of the above |

There are no aspect labels in the dataset, so a supervised classifier cannot be trained. We therefore use **topic modelling**, which groups reviews by content without labels, and then match each topic to an aspect. The topic model is BERTopic [Grootendorst, 2022], which is built on a pre-trained Transformer and is the project's Transformer model for this task (Section 1). The result, `results/topics.csv`, gives the topic and the aspect of all 146,675 reviews and is used by the competitor analysis (Section 7) and the dashboard.

## 4.2 Labelled reviews for evaluation

To measure how well the aspects are found, 250 reviews were labelled with one aspect each (`data/sample/aspects_labeled.csv`). They are the same 250 reviews that were labelled with an intent for Section 5, drawn at random from the 999-review sample (seed 42). Each review gets its **dominant** aspect: the one it talks about most, or "other" if none clearly dominates.

The labels were assigned by hand by one team member, who read each review and applied the definitions in Section 4.1. The scores in Section 4.5 measure how well the method agrees with these labels.

The labels are very unequal: 100 of the 250 reviews are "other" (many reviews are short and general, such as "great phone, love it"), while price and camera have only 7 reviews each.

Like the zero-shot intent model in Section 5, the method is not trained on these labels, but some of its settings are chosen with them. To keep the evaluation honest, the 250 reviews are split (seed 42) into **50 development reviews**, used to choose the settings, and **200 test reviews**, used only once for the final scores.

## 4.3 Method

The method (`src/mi/topics/model.py`) has four steps.

**1. Sentence embeddings.** Every review (the original text, `review_text`) is turned into a vector of 384 numbers by the pre-trained Transformer all-MiniLM-L6-v2 [Wang et al., 2020] from the Sentence-Transformers library [Reimers & Gurevych, 2019]. Reviews with similar meaning get vectors that point in similar directions, even when they use different words ("battery dies fast" and "doesn't hold a charge"). For all reviews this step was run on a Google Colab GPU (`notebooks/topics_colab.ipynb`).

**2. Clustering into topics.** BERTopic groups the vectors into topics in two steps:

- **UMAP** [McInnes et al., 2018] reduces the 384 numbers to 5, keeping reviews that are close in meaning close together (15 neighbours, cosine distance). Clustering works much better in few dimensions.
- **HDBSCAN** [Campello et al., 2013; McInnes et al., 2017] then finds dense groups of reviews. It does not need the number of topics in advance, and it marks reviews that belong to no group as *outliers*. A topic must have at least 50 reviews.

In a first trial on the 999-review sample, HDBSCAN's default way of choosing clusters put almost all reviews into two very large topics, because many reviews are short and similar ("great phone"). We therefore use the "leaf" selection, which keeps many small and specific topics. On all reviews this gives **404 topics**. 58.2% of the reviews are outliers at first.

**3. Topic words.** For each topic BERTopic finds its most typical words and two-word phrases with class-based TF-IDF: a word scores high if it is frequent in the topic but rare in the other topics. English stop words and the words "phone" and "cell", which occur in almost every review, are ignored. Table 4.2 shows examples.

**4. From topics to aspects.** 404 topics are too many to name by hand, and naming them by hand would be subjective. Instead, each topic is matched to an aspect automatically. Every aspect has a short description in review-like words, for example "battery life, battery drains fast, charging, charger, holds a charge". These descriptions and each topic are embedded with the same Transformer, and the topic gets the aspect whose description is most similar (cosine similarity). If even the best aspect is less similar than a threshold, the topic becomes "other". The descriptions were written from the aspect definitions, not from the labelled reviews.

## 4.4 Choice of settings

Three settings of the matching were chosen on the 50 development reviews, by the highest macro-F1:

- **How a topic is represented:** by its top words joined into a sentence, or by its centre (the average vector of its reviews).
- **The similarity threshold:** from 0.10 to 0.60 in steps of 0.05.
- **What to do with outliers:** label them "other", or move each one to the topic with the nearest centre.

The best combination uses the **top words**, a threshold of **0.25**, and moves outliers to the **nearest topic**, with a development macro-F1 of 0.400. Table 4.1 shows how the 404 topics and the reviews are distributed over the aspects with these settings, and Figure 4.1 the number of reviews per aspect.

**Table 4.1** Topics and reviews per aspect (all 146,675 reviews).

| Aspect | Topics | Reviews | % of reviews |
|---|---|---|---|
| other | 141 | 45,615 | 31.1 |
| durability | 80 | 28,164 | 19.2 |
| delivery / seller | 43 | 18,730 | 12.8 |
| price | 55 | 17,603 | 12.0 |
| performance | 31 | 12,341 | 8.4 |
| camera | 21 | 10,685 | 7.3 |
| battery | 22 | 9,380 | 6.4 |
| screen | 11 | 4,157 | 2.8 |

![Figure 4.1](../../reports/figures/topics_aspect_sizes.png)

**Figure 4.1** Number of reviews per aspect.

**Table 4.2** One clear example topic per aspect, with its top words (`results/topic_info.csv`). The examples were picked for clarity and are not always the largest topic of the aspect.

| Aspect | Topic | Top words | Reviews |
|---|---|---|---|
| battery | 58 | good battery, great battery, battery, battery life, life, lasts, dies, long | 808 |
| camera | 172 | camera, pictures, picture, clear, amazing, absolutely, quality, love | 1,429 |
| screen | 30 | touch screen, touch, screen, stopped, stopped working, working, does work, respond | 564 |
| price | 205 | good price, good, price, reasonable, easy use, price good, great price, excellent | 1,459 |
| performance | 8 | freezes, freeze, restart, constantly, slow, times, started, keeps | 867 |
| delivery / seller | 98 | refund, warranty, amazon, apple, told, contacted, seller, return | 1,145 |
| durability | 19 | dont buy, waste, waste money, did work, money, buy, return, didnt work | 1,345 |
| other | 3 | loves, son, daughter, husband, mom, wife, dad, gift | 1,137 |

Most topics are clear and specific: topic 8 is about phones that freeze and restart, topic 98 about refunds and warranty claims, topic 3 about phones bought as gifts.

## 4.5 Results

Table 4.3 and Figure 4.2 give the results on the 200 test reviews. The method assigns the correct aspect to **45.5%** of them, with a **macro-F1 of 0.445**. For comparison, always predicting the most frequent aspect, "other", would give an accuracy of 39.0% but a macro-F1 of only 0.070, since it never finds any real aspect.

**Table 4.3** Aspect results on the 200 test reviews.

| Aspect | Test reviews | Precision | Recall | F1 |
|---|---|---|---|---|
| battery | 16 | 0.500 | 0.625 | 0.556 |
| camera | 6 | 0.500 | 0.667 | 0.571 |
| screen | 10 | 0.400 | 0.200 | 0.267 |
| price | 6 | 0.214 | 0.500 | 0.300 |
| performance | 29 | 0.500 | 0.345 | 0.408 |
| delivery / seller | 28 | 0.750 | 0.536 | 0.625 |
| durability | 27 | 0.269 | 0.519 | 0.354 |
| other | 78 | 0.541 | 0.423 | 0.475 |
| **Accuracy / macro-F1** | 200 | | | **0.455 / 0.445** |

![Figure 4.2](../../reports/figures/cm_topics_bertopic.png)

**Figure 4.2** Confusion matrix of the aspects on the 200 test reviews.

The aspects with clear, specific words are found best: delivery / seller (F1 0.625, with the highest precision, 0.75), camera (0.571) and battery (0.556). Screen is the hardest (F1 0.267): only 2 of the 10 screen reviews are found. Screen problems are often described as a broken or unresponsive phone, so these reviews end up in durability topics (4 of the 10).

## 4.6 Error analysis

The confusion matrix shows two main kinds of error.

**Durability is predicted too often.** It is predicted for 52 of the 200 test reviews, but only 27 are really about durability, so its precision is only 0.269. The reason is visible in the topic words. Some topics consist of short, general verdicts such as "excellent product, good product, recommend product" (topic 14, 1,291 reviews), and the word "product" makes them more similar to the durability description ("build quality") than to any other aspect. Many reviews labelled "other" therefore receive durability (21 of the 78 "other" test reviews). The same happens on a smaller scale with other aspects: topic 397 ("decent, fast, great good, applications ...") is labelled battery, and topic 0, the largest topic, mixes camera, apps, screen and music and is labelled camera.

**"Other" and the real aspects are mixed up in both directions.** 45 of the 78 "other" reviews receive a real aspect, and 28 of the 122 reviews with a real aspect are labelled "other". Many reviews mention an aspect only in passing ("great phone, good battery, fast shipping"), and whether one aspect dominates is often a matter of judgement, even for a human labeller.

Two further reasons limit the results:

- **One topic, one aspect.** All reviews of a topic get the same aspect, so a topic that mixes several aspects is wrong for part of its reviews.
- **Outliers.** 58.2% of the reviews were outliers and were moved to the nearest topic. This was better on the development reviews than labelling them all "other", but these reviews fit their new topic less well than the original members.

## 4.7 Limitations and possible improvements

- The labels were made by one person. A second labeller for part of the reviews would allow measuring how consistent they are.
- The evaluation uses only 200 test reviews, with as few as 6 for price and camera, so the per-aspect scores are uncertain: one more correct camera review changes its recall by 17 points.
- Because durability is predicted too often, the number of durability reviews in Table 4.1 (19.2%) is probably too high. The competitor analysis (Section 7.1.5) reads its aspect results as tendencies for this reason.
- The method could be improved by naming topics with more specific descriptions (for example, adding a "general praise" description that maps to "other"), by allowing more than one aspect per review, or by using the labels to train a small classifier on top of the sentence embeddings. The last option would, however, need many more labelled reviews than the 250 we have.

Despite these errors, the method finds aspects without any training labels, and it is clearly better than the simple baseline. Its large, clear topics, such as freezing phones, refunds or battery life, give a useful overview of what customers talk about.
