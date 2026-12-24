# 1. Introduction

Online reviews are one of the richest sources of information about how customers see a product. A phone maker can learn from them which features people value, which problems make them return a phone, and how its products compare with those of its competitors. Reading hundreds of thousands of reviews by hand is not possible, so this project uses natural language processing (NLP) to turn a large collection of Amazon reviews of unlocked mobile phones into market insights.

The system answers four questions about each brand:

1. **Sentiment.** Is a review negative, neutral or positive?
2. **Topics.** Which aspect of the phone (battery, camera, screen, price, ...) does a review talk about?
3. **Intent.** Is the customer complaining, praising, suggesting an improvement or comparing the phone with another one?
4. **Keywords.** Which short phrases sum up what customers like and dislike about each brand?

The answers are combined into a competitor analysis and shown in an interactive Streamlit dashboard.

The code, the trained models and all results are available at https://github.com/JanaEhab1/market-intelligence-nlp-project. The README explains how to download the dataset and run every step.

## 1.1 Techniques

The course requires the project to apply five sequence-modelling techniques: RNN, LSTM, GRU, HMM and Transformer. Table 1.1 shows where each one is used. RNN, LSTM, GRU and HMM all solve the same task, sentiment classification, on the same training and test data. This is the only task with enough labelled data to train them (117,340 training reviews), and it lets the report compare the four models directly. The Transformer models are used for topics, intent and keywords, where we have few or no labels and therefore rely on pre-trained models.

**Table 1.1** Techniques used in the project.

| Technique | Task | Model |
|---|---|---|
| LSTM | Sentiment | Bidirectional LSTM (Section 3.3) |
| HMM | Sentiment | One hidden Markov model per class (Section 3.4) |
| GRU | Sentiment | GRU classifier (Section 3.5) |
| RNN | Sentiment | Simple RNN classifier (Section 3.5) |
| Transformer | Topics | BERTopic (Section 4) |
| Transformer | Intent | Zero-shot classification (Section 5) |
| Transformer | Keywords | Sentence-BERT embeddings (Section 6) |

## 1.2 Report structure

Section 2 describes the dataset, how it was cleaned and split, and what an exploratory analysis showed. Section 3 presents the sentiment models and compares them. Sections 4 and 5 cover topics and intent, Section 6 the keywords, and Section 7 the competitor analysis and the dashboard. Section 8 concludes.
