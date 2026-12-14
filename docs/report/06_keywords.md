# 6. Keywords per brand

## 6.1 Goal

Sentiment scores say *how* customers feel about a brand but not *why*. The keyword module finds, for every brand, the short phrases that best describe its positive reviews and its negative reviews: what customers praise and what they complain about. The result, `results/keywords.json`, contains 15 positive and 15 negative phrases for each of the 22 brands and is shown in the dashboard.

## 6.2 Method

The method (`src/mi/keywords/extract.py`) is based on the idea of KeyBERT [Grootendorst, 2020]: a good keyword is a phrase whose meaning is close to the meaning of the documents it describes. Meaning is measured with Sentence-BERT embeddings [Reimers & Gurevych, 2019], using the pre-trained Transformer model all-MiniLM-L6-v2 [Wang et al., 2020], which maps any text to a vector of 384 numbers such that texts with similar meanings get similar vectors.

For each brand the steps are:

1. **Reviews.** Take the brand's positive and negative reviews, as given by the star ratings, at most 2,000 of each for speed. Reviews written in Spanish (2,043 reviews in the whole dataset) are skipped with a simple word-count rule, since they produced Spanish phrases.
2. **Average meaning.** Embed every review and average the vectors, which gives one vector for the positive reviews and one for the negative reviews. KeyBERT normally embeds one document; we embed the reviews one by one because the model only reads the first 256 tokens of a text.
3. **Candidates.** Collect all words and two-word phrases that occur in several reviews, without common English stop words, brand names and words that say nothing about quality ("phone", "bought", ...).
4. **Score.** In a first version, each phrase was scored by its similarity to the average vector of its side. This selected general phone words such as "galaxy" and "verizon" for both the positive and the negative side, because all reviews are about phones. We therefore score a phrase by its similarity to its own side *minus* its similarity to the other side, which keeps what is specific to praise or to complaints.
5. **Select.** Choose 15 phrases with maximal marginal relevance [Carbonell & Goldstein, 1998], which balances a high score against similarity to the phrases already chosen, so that near-duplicates such as "great camera" and "camera great" are not both selected.

The whole run takes about 17 minutes on a laptop CPU.

## 6.3 Results

Table 6.1 shows the first phrases for some brands. The phrases point to concrete strengths and problems. Several known issues appear, such as the boot-loop problem of LG phones and the pre-installed Chinese apps on Huawei and Lenovo phones. They also reveal what kind of product a brand sells: Kyocera's positive phrases ("durable", "great gift", "senior") suggest simple, robust phones bought for older relatives; the OtterBox reviews are about protective cases ("great protects", "clip broke"); and CNPGD sells smart watches ("watch looks", "band broke").

**Table 6.1** Examples of keywords.

| Brand | Positive | Negative |
|---|---|---|
| Samsung | great features, lightweight, reasonable price | unable charge, screen freezes, dropped calls |
| Apple | great brand, great looks, fast delivery | locked verizon, battery die, broken screen |
| BLU | value money, pleasantly surprised, stock launcher | battery drains, apn settings, screen freezes |
| LG | quality great, love keyboard | hardware defect, bootloop problem |
| Motorola | expandable storage, best budget | defective battery, dropped calls |
| Huawei | excellent performance, best battery | apps chinese, software problem |
| Kyocera | durable, great gift, senior | drops calls, freezing |
| OtterBox | great protects, awesome price | clip broke, wrong size |

## 6.4 Evaluation

There is no labelled set of "correct" keywords, so the keywords cannot be given an accuracy like the classifiers. As an objective check, we counted for each of the 660 phrases how often it occurs in the brand's positive reviews and in its negative reviews. If the method works, a positive phrase should be more frequent in positive reviews and a negative phrase in negative ones. This holds for 629 of the 660 phrases (95%), although the method never counts word frequencies itself.

Most of the remaining 5% are phrases that customers use in both kinds of review, such as "battery life" or "4g lte". A few show the main limitation of the method: it scores short phrases without their sentence, so it does not see negation. For example, "bulky" appears among Huawei's positive phrases because of reviews that say the phone is "not bulky".
