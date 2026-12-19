# 8. Conclusion

This project turned 146,675 Amazon reviews of unlocked mobile phones from 22 brands into market insights: how customers feel about each brand, what they talk about, what they complain about, and how the brands compare. All five required techniques (RNN, LSTM, GRU, HMM and Transformer) were applied, and the results are combined in a competitor analysis and an interactive dashboard.

## 8.1 What the models showed

**Table 8.1** Main results of each task.

| Task | Model | Test reviews | Accuracy | Macro-F1 |
|---|---|---|---|---|
| Sentiment (3 classes) | GRU | 29,335 | 0.827 | **0.705** |
| | BiLSTM | 29,335 | **0.835** | 0.694 |
| | RNN | 29,335 | 0.793 | 0.682 |
| | HMM | 29,335 | 0.783 | 0.639 |
| Topics (8 aspects) | BERTopic | 200 | 0.455 | 0.445 |
| Intent (5 classes) | Zero-shot BART | 200 | 0.710 | 0.402 |

- **Sentiment.** The three neural networks are better than the HMM, because they learn the meaning of words. The GRU and the BiLSTM are close: the GRU has the best macro-F1 and the BiLSTM the best accuracy. Neutral reviews are the hardest class for every model.
- **Topics and intent.** Pre-trained Transformers gave useful results without training on our own labels, but clearly less reliable ones. They are good enough to show tendencies over thousands of reviews, not to judge a single review.
- **Keywords.** Comparing the positive and the negative reviews of a brand gave specific phrases: 95% of the 660 phrases are more frequent on their own side.

The scores of the three tasks should not be compared with each other, because the classes and the test sets are different.

## 8.2 What the reviews say about the market

- **Durability is the most common problem.** It is the first pain point of 21 of the 22 brands. Delivery and seller problems and the battery follow. A brand that improves on these points can stand out from its competitors.
- **Battery reviews are the most negative.** Almost half of them (49.3%) are negative. Price is the opposite: only 10.4% of the reviews about price are negative.
- **Brands differ in their strengths and weaknesses.** LG is stronger than its competitors on the battery but weaker on the screen, and BlackBerry's largest weakness is delivery and sellers.

## 8.3 What we learned

- **Cleaning mattered more than expected.** 60% of the reviews were copies. Before they were removed, 64% of the test reviews also appeared in the training set, which would have made every model look better than it is.
- **Accuracy alone is misleading.** Always predicting "positive" would already give 64% accuracy, so macro-F1 was needed to see how the models handle the small classes.
- **The purpose decides the model.** The GRU has the highest macro-F1, but we used the BiLSTM for the brand comparison because its share of neutral predictions is closer to the real one.

## 8.4 Limitations

- **Labels.** The sentiment labels come from the stars, which do not always match the text. The topic and intent models were tested on only 200 reviews, each labelled by one person, and some classes have very few examples.
- **Errors add up.** The competitor analysis uses the predictions of other models. BERTopic assigns the correct aspect to fewer than half of the test reviews and predicts durability too often, so the size of the durability problem is probably overestimated.
- **One label per review.** A review that praises the screen and criticises the battery gets only one sentiment, one aspect and one intent. The intent model therefore misses complaints in mixed reviews.
- **One source.** The results describe customers who wrote a review on Amazon, not all phone buyers.

## 8.5 Future work

- Label more reviews, with at least two people per review, and use them to train models for topics and intent.
- Predict a sentiment for each aspect instead of one for the whole review, so that mixed reviews are handled correctly.
- Train each sentiment model several times, to check whether the small differences between them are real.
- Fine-tune a Transformer for sentiment and compare it with the four models on the same test set.
