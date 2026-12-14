# 3. Sentiment classification

## 3.1 Task

Given the text of a review, the model predicts one of three classes: negative, neutral or positive. The labels come from the star ratings (Section 2.3). Four models are trained for this task, one for each of the sequence-modelling techniques RNN, LSTM, GRU and HMM, so that they can be compared on exactly the same data.

## 3.2 Common setup

All four models follow the same rules so that their results are comparable:

- They read the cleaned text (`review_clean`) and are trained only on the training set (117,340 reviews).
- Settings are chosen on a validation set of 10% (11,734 reviews), taken from the training set with a stratified split. The test set (29,335 reviews) is used once, for the final evaluation.
- All models are evaluated with the same function (`mi.common.evaluation.evaluate`), which reports accuracy, precision, recall and F1 for each class, the macro-F1 and the confusion matrix.

Because the classes are imbalanced, we regard **macro-F1** as the main measure and accuracy as a second one.

## 3.3 Bidirectional LSTM

### Model

A long short-term memory network (LSTM) [Hochreiter & Schmidhuber, 1997] is a recurrent neural network that reads a sequence one token at a time and keeps a memory of what it has read. Gates decide what to keep in and what to remove from the memory, which lets the network use context from far back in the text. A bidirectional LSTM [Schuster & Paliwal, 1997] runs two LSTMs, one from the first word to the last and one in the opposite direction, so each prediction can use the context on both sides.

Our model, implemented in PyTorch [Paszke et al., 2019] in `src/mi/sentiment/lstm.py`, has four steps:

1. **Tokens.** The review is split into words. A vocabulary is built from the training set only: the words that appear at least twice, up to 30,000 words, which gives 24,453 words. Other words are mapped to an "unknown" token. Reviews are cut at 200 tokens.
2. **Embedding.** Each word id is mapped to a learned vector of 128 numbers.
3. **BiLSTM.** A bidirectional LSTM with 128 hidden units per direction reads the embedded review. The last hidden states of the two directions are joined into one vector of 256 numbers.
4. **Output.** A linear layer maps this vector to three scores, one per class, and a softmax turns them into probabilities.

### Training

The model is trained with the Adam optimiser [Kingma & Ba, 2015] (learning rate 0.001, batches of 128 reviews) and a cross-entropy loss. Three measures deal with the main difficulties of the data:

- **Class imbalance.** The loss uses class weights inversely proportional to the class sizes (negative 1.24, neutral 3.77, positive 0.52), so an error on the rare neutral class costs about three times as much as an error on a negative review.
- **Overfitting.** Dropout [Srivastava et al., 2014] with rate 0.3 is applied to the embeddings and to the LSTM output. After each epoch the macro-F1 on the validation set is computed, the best model so far is kept, and training stops early when the validation score has not improved for two epochs.
- **Training time.** Padding every review to 200 tokens wastes most of the computation, since the median review has only 25 words. We group reviews of similar length into the same batch and pad each batch only to its longest review. In our measurements this made training about five times faster on a laptop CPU; the full training took 41 minutes.

Table 3.1 shows the training progress. The validation macro-F1 increases until epoch 4 and drops slightly in epoch 5, so the model from epoch 4 is kept. A trial on only 10,000 training reviews started to overfit after the second epoch (the training loss kept falling while the validation score dropped), which shows that the full training set is needed.

**Table 3.1** Training of the BiLSTM.

| Epoch | Training loss | Validation macro-F1 |
|---|---|---|
| 1 | 0.781 | 0.648 |
| 2 | 0.656 | 0.675 |
| 3 | 0.609 | 0.694 |
| 4 | 0.573 | **0.701** |
| 5 | 0.544 | 0.699 |

### Adjusting the neutral class

On the test set, the trained model reaches an accuracy of 80.4% and a macro-F1 of 0.691. Its confusion matrix (Figure 3.1) shows a side effect of the class weights: the model predicts "neutral" for 18% of the reviews, twice the real share of 9%. In particular, 2,369 positive reviews are labelled neutral.

To correct this without retraining, the predicted neutral probability is multiplied by a factor before the class with the highest probability is chosen. The factor was chosen on the **validation set** (Table 3.2). A factor of 0.45 keeps the validation macro-F1 almost at its best value (0.706 against 0.707 for 0.6) and brings the share of neutral predictions down to 9.6%, close to the real share. We prefer it to 0.6 because the predictions are also used to count the share of each sentiment per brand (Section 7), and those counts should be realistic. The factor is stored with the model, so every later prediction uses it.

**Table 3.2** Choice of the neutral factor on the validation set.

| Neutral factor | Macro-F1 | Accuracy | Predicted neutral |
|---|---|---|---|
| 1.0 (no change) | 0.701 | 81.1% | 17.8% |
| 0.6 | 0.707 | 83.3% | 12.5% |
| **0.45** | 0.706 | 84.4% | 9.6% |
| 0.3 | 0.692 | 85.1% | 6.4% |

### Results

Table 3.3 gives the test results before and after the adjustment, and Figure 3.2 the final confusion matrix. The adjustment raises the accuracy from 80.4% to 83.5% and the macro-F1 from 0.691 to 0.694. The F1 for positive and negative reviews rises, while the F1 for neutral falls slightly (0.365 to 0.341), because the model now finds fewer of the real neutral reviews (recall 56% to 36%) but is right more often when it predicts neutral (precision 27% to 32%).

**Table 3.3** BiLSTM results on the test set.

| | Accuracy | Macro-F1 | F1 negative | F1 neutral | F1 positive |
|---|---|---|---|---|---|
| Before adjustment | 0.804 | 0.691 | 0.810 | 0.365 | 0.898 |
| After adjustment | **0.835** | **0.694** | **0.827** | 0.341 | **0.913** |

![Figure 3.1](../../reports/figures/cm_sentiment_bilstm_unscaled.png)

**Figure 3.1** Confusion matrix of the BiLSTM before the neutral adjustment (test set).

![Figure 3.2](../../reports/figures/cm_sentiment_bilstm.png)

**Figure 3.2** Confusion matrix of the final BiLSTM (test set).

## 3.4 Hidden Markov model

### Model

A hidden Markov model (HMM) [Rabiner, 1989] describes a sequence of observations, here the words of a review, as produced by a sequence of hidden states. Each state has its own probability for every word, and the model has probabilities for moving from one state to the next. Unlike the neural networks, an HMM is a *generative* model: it learns how the reviews of a class are written rather than how to tell classes apart.

We use it for classification as follows (`src/mi/sentiment/hmm.py`, using the hmmlearn library [hmmlearn]):

1. A vocabulary of the 3,000 most frequent training words is built; every other word becomes one "unknown" symbol. Reviews are cut at 100 words.
2. One HMM is trained for each class, on reviews of that class only, with the Baum-Welch (expectation-maximisation) algorithm. Each HMM is trained on 6,000 reviews, the same number per class, so that the neutral model gets as much data as the others.
3. For a new review, each HMM computes how likely it is to have produced the review (the log-likelihood). The class prior, the share of the class in the training data, is added, and the class with the highest score wins.

A word that never occurs in the training reviews of a class would get probability zero, which would make the whole review impossible for that class. To avoid this, a small constant is added to all word probabilities (smoothing).

### Settings

The number of hidden states, the vocabulary size and the number of training reviews were chosen on the validation set (Table 3.4). More hidden states made the results worse: with only a few thousand reviews per class there is not enough data to estimate the extra parameters. More training data and a larger vocabulary helped slightly. With these settings, training and evaluation take about 4 minutes on a laptop CPU.

**Table 3.4** HMM settings compared on the validation set (3,000 validation reviews, class prior included).

| Hidden states | Vocabulary | Reviews per class | Macro-F1 | Accuracy |
|---|---|---|---|---|
| 2 | 2,000 | 2,000 | 0.615 | 76.4% |
| 4 | 2,000 | 2,000 | 0.597 | 71.3% |
| **2** | **3,000** | **6,000** | **0.629** | **77.9%** |
| 3 | 3,000 | 6,000 | 0.622 | 76.2% |

### Results

On the test set the HMM reaches an accuracy of 78.4% and a macro-F1 of 0.639 (Table 3.5, Figure 3.3).

![Figure 3.3](../../reports/figures/cm_sentiment_hmm.png)

**Figure 3.3** Confusion matrix of the HMM (test set).

## 3.5 GRU and RNN

*[To be added by Habiba (GRU) and Nada (RNN): model, settings, training and results, in the same structure as Sections 3.3 and 3.4.]*

## 3.6 Comparison

**Table 3.5** Sentiment models on the test set (29,335 reviews).

| Model | Accuracy | Macro-F1 | F1 negative | F1 neutral | F1 positive | Training time (CPU) |
|---|---|---|---|---|---|---|
| BiLSTM | **0.835** | **0.694** | **0.827** | **0.341** | **0.913** | 41 min |
| HMM | 0.784 | 0.639 | 0.757 | 0.284 | 0.876 | 4 min |
| GRU | *tbd* | | | | | |
| RNN | *tbd* | | | | | |

The BiLSTM is better than the HMM for every class. The largest difference is between positive and negative reviews: the HMM labels 925 negative reviews as positive and 1,192 positive reviews as negative, against 388 and 799 for the BiLSTM. The HMM sees a review only as a sequence of word symbols with two hidden states and has no notion of word meaning, so a phrase such as "not good" is hard for it. The BiLSTM learns word meanings through its embeddings and uses the context on both sides of every word. The HMM also uses only 3,000 different words and 18,000 training reviews, against 24,453 words and 105,606 reviews for the BiLSTM. On the other hand, the HMM trains ten times faster, needs no neural-network library and is easier to inspect.

**The neutral class** is the hardest for every model. A three-star review often mixes praise and criticism ("great screen but the battery is weak"), and customers do not use the stars consistently: some give three stars to a review that reads as positive, others four stars to a complaint. Part of the remaining error is therefore noise in the labels rather than a failure of the models.

## 3.7 Predictions for the other modules

The final BiLSTM predicts the sentiment of all 146,675 reviews (`python -m mi.sentiment.predict`), which takes about 1.5 minutes. The result, `results/sentiment_predictions.csv`, contains the review id, the predicted class and the model's confidence, and is used by the competitor analysis and the dashboard. On the test part of this file the accuracy is 83.5%, the same as in the evaluation above. The predictions contain 61% positive, 29% negative and 10% neutral reviews, close to the real proportions (64 / 27 / 9%).
