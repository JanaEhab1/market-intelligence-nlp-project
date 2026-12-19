# 3. Sentiment classification

## 3.1 Task

Given the text of a review, the model predicts one of three classes: negative, neutral or positive. The labels come from the star ratings (Section 2.3). Four models are trained for this task, one for each of the sequence-modelling techniques RNN, LSTM, GRU and HMM, so that they can be compared on exactly the same data.

## 3.2 Common setup

All four models follow the same rules so that their results are comparable:

- They read the cleaned text (`review_clean`) and are trained only on the training set (117,340 reviews).
- Settings are chosen on a validation set of 10% (11,734 reviews), taken from the training set with a stratified split. The test set (29,335 reviews) is used only for evaluation, never to choose a setting. The BiLSTM was evaluated on it twice, before and after the neutral adjustment (Section 3.3). The first result showed that the model predicted neutral too often, but the size of the adjustment was chosen on the validation set.
- All models are evaluated with the same function (`mi.common.evaluation.evaluate`), which reports accuracy, precision, recall and F1 for each class, the macro-F1 and the confusion matrix. The measures are computed with scikit-learn [Pedregosa et al., 2011].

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

On the test set the HMM reaches an accuracy of 78.4% and a macro-F1 of 0.639 (Table 3.9, Figure 3.3).

![Figure 3.3](../../reports/figures/cm_sentiment_hmm.png)

**Figure 3.3** Confusion matrix of the HMM (test set).

## 3.5 GRU and RNN

### 3.5.1 Bidirectional GRU

#### Model

A gated recurrent unit (GRU) [Cho et al., 2014] is a recurrent network that, like the LSTM, uses gates to control its memory, but with a simpler design. At every word it keeps a single hidden vector and uses two gates. The **reset gate** decides how much of the previous hidden vector is used to form a new candidate state from the current word. The **update gate** then mixes the old hidden vector and the candidate: if it is close to 0 the old memory is kept almost unchanged, and if it is close to 1 the memory is replaced. The GRU has no separate cell state and one gate fewer than the LSTM, so it has fewer parameters and is faster to train. The gates still let it carry information across long reviews, which a plain RNN finds difficult.

Our model, implemented in PyTorch [Paszke et al., 2019] in `src/mi/sentiment/gru.py`, has five steps:

1. **Tokens.** The review is split into words, numbers and contractions ("don't"). Exclamation and question marks are kept as tokens, because they often carry sentiment ("never again!!"). The vocabulary is built from the training set only: the words that appear at least twice, up to 30,000 entries, which gives 24,240 entries. Other words are mapped to an "unknown" token. Reviews are cut at 256 tokens, which affects 2.6% of the training reviews.
2. **Embedding.** Each word id is mapped to a learned vector of 100 numbers.
3. **Bidirectional GRU.** Two GRUs with 96 hidden units each read the review, one from the first word to the last and one in the opposite direction [Schuster & Paliwal, 1997]. Their outputs are joined, so every word gets a vector of 192 numbers that describes it in the context of the whole review.
4. **Pooling.** Instead of using only the last hidden state, we combine the outputs at all real words (padding is excluded) in two ways. The *mean* summarises the whole review. The *maximum* of each number keeps the strongest single signal, such as one "terrible" in a long and otherwise neutral review. Together they give a vector of 384 numbers.
5. **Output.** Dropout [Srivastava et al., 2014] with rate 0.35, then a linear layer gives three scores, which a softmax turns into probabilities.

The model has 2.54 million parameters, about 25% fewer than the BiLSTM (3.39 million). Most of them (2.42 million) are in the embedding table.

#### Training

The training set is split as for the other models: 105,606 reviews for training and 11,734 for validation (stratified, seed 42). The model is trained with the AdamW optimiser [Loshchilov & Hutter, 2019] (learning rate 0.002, weight decay 0.0001, batches of 64 reviews) and a cross-entropy loss. The following choices deal with the difficulties of the data:

- **Class imbalance.** The loss uses class weights inversely proportional to the class sizes (negative 1.24, neutral 3.77, positive 0.52), as for the BiLSTM.
- **Overfitting.** Dropout is applied to the embeddings and before the output layer. After each epoch the macro-F1 on the validation set is computed and the best model is kept. The learning rate is halved whenever the validation score does not improve, and training stops when it has not improved for two epochs.
- **Stable training.** The gradients are clipped to a norm of 5, which prevents single large updates.
- **Speed.** Reviews of similar length are grouped into the same batch, so each batch is padded only to its own longest review. The full run was done on a Google Colab T4 GPU (`notebooks/gru_colab.ipynb`); the same code also runs on a laptop CPU.

Table 3.5 shows the training progress. The validation macro-F1 is highest after epoch 2 and does not improve in epochs 3 and 4, so training stops after epoch 4 and the model from epoch 2 is kept. The training loss keeps falling after epoch 2 while the validation score does not rise, which shows that the model starts to overfit and that early stopping is needed.

**Table 3.5** Training of the GRU.

| Epoch | Training loss | Validation macro-F1 |
|---|---|---|
| 1 | 0.749 | 0.657 |
| 2 | 0.632 | **0.708** |
| 3 | 0.597 | 0.697 |
| 4 | 0.549 | 0.707 |

#### Adjusting the neutral class

As with the BiLSTM, the class weights make the model predict "neutral" too often. After training, a constant is added to the neutral log-probability before the class with the highest score is chosen. Adding a constant *b* to the log-probability is the same as multiplying the probability by e<sup>*b*</sup>. The constant was chosen on the **validation set** from the values −1.5 to 0.5 in steps of 0.1, by the highest macro-F1. The best value was −0.2, which multiplies the neutral probability by 0.82. The constant is stored with the model, so every later prediction uses it.

We chose the constant only by macro-F1, the main measure of this chapter. As a result, the GRU still predicts neutral for 14.1% of the test reviews, against a real share of 8.8%. The BiLSTM, whose factor was also chosen for a realistic share of neutral predictions, predicts 10.0%. This is one reason why the BiLSTM, not the GRU, makes the predictions used by the other modules (Section 3.7).

#### Results

On the test set the GRU reaches an accuracy of 82.7% and a macro-F1 of 0.705 (Table 3.6, Figure 3.4).

**Table 3.6** GRU results on the test set, per class.

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Negative | 0.833 | 0.808 | 0.821 |
| Neutral | 0.310 | 0.495 | 0.381 |
| Positive | 0.947 | 0.881 | 0.913 |
| **Macro average** | | | **0.705** |

Compared with the BiLSTM (Table 3.3), the GRU has the higher macro-F1 (0.705 against 0.694) but a slightly lower accuracy (82.7% against 83.5%). The difference is almost entirely in the neutral class: the GRU finds about half of the real neutral reviews (recall 49.5%, against 36.3%), and its neutral F1 is 0.381 against 0.341. The price is more positive and negative reviews labelled neutral (1,660 and 1,195, against 1,267 and 730), which lowers the accuracy, because those two classes are much larger. The GRU confuses the two opposite classes less often: it labels 321 negative reviews as positive and 581 positive reviews as negative, against 388 and 799 for the BiLSTM. The F1 for positive reviews is the same for both models (0.913).

The two models are close, and the GRU is the smaller of the two. A likely reason for its slightly better macro-F1 is the mean and max pooling, which lets the classifier use every word of the review rather than only the final states. With only one training run per model, a difference of 0.01 in macro-F1 should not be over-interpreted.

![Figure 3.4](../../reports/figures/cm_sentiment_gru.png)

**Figure 3.4** Confusion matrix of the GRU (test set).

### 3.5.2 RNN

#### Model

A recurrent neural network (RNN) [Elman, 1990] is the simplest network for sequences. It reads the review one token at a time and keeps a single hidden vector as its memory. At every token the new hidden vector is computed from the current word and the previous hidden vector, through one weight matrix and a tanh function. Unlike the LSTM and the GRU it has **no gates**, so it cannot decide what to keep or forget. When the error is passed back through many time steps, it is multiplied by the same matrix again and again, so it tends to shrink to nothing (vanishing gradients) or to grow very large (exploding gradients) [Bengio et al., 1994]. In practice a plain RNN therefore remembers mostly the last part of a long text. We include it as the baseline for the gated networks.

Our model, written in PyTorch in `src/mi/sentiment/rnn.py`, has four steps:

1. **Tokens.** The cleaned review is lower-cased and split into words. "!" and "?" are kept as separate tokens because they carry feeling; other punctuation is dropped. The vocabulary is built from the training part only (words seen at least twice, at most 30,000 words); other words become an "unknown" token. Reviews are cut or padded to 200 tokens.
2. **Embedding.** Each word id is mapped to a learned vector of 128 numbers.
3. **RNN and pooling.** A one-layer, one-direction RNN with 128 hidden units reads the review. Instead of using only the last hidden vector, we take the **mean of the hidden vectors over the real (non-padding) tokens**. Because a plain RNN forgets the beginning of long reviews, the mean lets words from the whole review reach the classifier.
4. **Output.** Dropout (rate 0.3) and a linear layer map the pooled vector to three scores, one per class.

#### Training

The setup follows Section 3.2. The model is trained with Adam (learning rate 0.001, batches of 128 reviews) and a cross-entropy loss with the same inverse-frequency class weights as the BiLSTM (negative 1.24, neutral 3.77, positive 0.52). Two measures are specific to the RNN:

- **Gradient clipping.** Before every update the gradients are scaled down if their total norm is above 1.0 [Pascanu et al., 2013]. This prevents the exploding gradients that a plain RNN is prone to.
- **Early stopping.** After each epoch the macro-F1 on the validation set is computed and the best model is kept. Training stops when it has not improved for two epochs, with at most eight epochs.

The full training ran on a T4 GPU in Google Colab and took about 4 seconds per epoch (Table 3.7). The validation macro-F1 is highest after epoch 6 and then falls, while the training loss keeps falling: the model starts to overfit. The model from epoch 6 is kept.

**Table 3.7** Training of the RNN.

| Epoch | Training loss | Validation macro-F1 |
|---|---|---|
| 1 | 0.772 | 0.660 |
| 2 | 0.657 | 0.647 |
| 3 | 0.609 | 0.667 |
| 4 | 0.573 | 0.678 |
| 5 | 0.537 | 0.676 |
| 6 | 0.505 | **0.686** |
| 7 | 0.471 | 0.682 |
| 8 | 0.433 | 0.676 |

#### Results

On the test set the RNN reaches an accuracy of 79.3% and a macro-F1 of 0.682 (Table 3.8, Figure 3.5). The test macro-F1 is close to the best validation value (0.686), so the validation set was a fair guide.

**Table 3.8** RNN results on the test set, per class.

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Negative | 0.830 | 0.754 | 0.790 |
| Neutral | 0.266 | 0.564 | 0.362 |
| Positive | 0.950 | 0.841 | 0.892 |
| **Macro average** | | | **0.682** |

The RNN finds more of the real neutral reviews than any other model (recall 56.4%), but it also predicts neutral far too often: 18.7% of its test predictions are neutral, against a real share of 8.8%. Many positive (2,403) and negative (1,624) reviews are labelled neutral, which lowers the accuracy and the precision for neutral. Unlike the BiLSTM and the GRU, no adjustment of the neutral class was applied after training, so the effect of the class weights is fully visible. The RNN rarely confuses the two opposite classes: it labels 323 negative reviews as positive and 590 positive reviews as negative, fewer than the BiLSTM (388 and 799).

Compared with the other models (Table 3.9), the RNN is clearly better than the HMM (macro-F1 0.682 against 0.639) but below the gated networks (0.694 for the BiLSTM, 0.705 for the GRU). This is the expected order: the RNN learns word meanings, which the HMM cannot, but without gates it keeps less of a long review than the LSTM and the GRU. The gap to the gated models is small in macro-F1 (about 0.01 to 0.02), partly thanks to the mean pooling; it is larger in accuracy (79.3% against 82.7–83.5%) because of the many neutral predictions.

![Figure 3.5](../../reports/figures/cm_sentiment_rnn.png)

**Figure 3.5** Confusion matrix of the RNN (test set).

## 3.6 Comparison

Table 3.9 compares the four models on the same test set, ordered by macro-F1.

**Table 3.9** Sentiment models on the test set (29,335 reviews).

| Model | Accuracy | Macro-F1 | F1 negative | F1 neutral | F1 positive | Predicted neutral | Training time |
|---|---|---|---|---|---|---|---|
| GRU | 0.827 | **0.705** | 0.821 | **0.381** | **0.913** | 14.1% | not recorded (T4 GPU) |
| BiLSTM | **0.835** | 0.694 | **0.827** | 0.341 | **0.913** | 10.0% | 41 min (CPU) |
| RNN | 0.793 | 0.682 | 0.790 | 0.362 | 0.892 | 18.7% | about 35 s (T4 GPU) |
| HMM | 0.784 | 0.639 | 0.757 | 0.284 | 0.876 | 11.3% | 4 min (CPU) |

The real share of neutral reviews in the test set is 8.8%. The training times were measured on different hardware, so they can only be compared within the same device.

**Neural networks and the HMM.** All three neural networks have a higher F1 than the HMM for every class. The clearest difference is between the two opposite classes: the HMM labels 925 negative reviews as positive and 1,192 positive reviews as negative, against 388 and 799 for the BiLSTM, 323 and 590 for the RNN, and 321 and 581 for the GRU. The HMM sees a review only as a sequence of word symbols with two hidden states and has no notion of word meaning, so a phrase such as "not good" is hard for it. The neural networks learn word meanings through their embeddings. The HMM also uses only 3,000 different words and 18,000 training reviews, against more than 24,000 words and 105,606 reviews for the BiLSTM and the GRU. On the other hand, it trains in 4 minutes on a laptop CPU, ten times faster than the BiLSTM, and is easier to inspect.

**Gated networks and the plain RNN.** The GRU and the BiLSTM are better than the RNN in both accuracy and macro-F1. Part of this gap comes from the neutral adjustment, which the RNN does not have. Without it, the BiLSTM reaches an accuracy of 80.4% and a macro-F1 of 0.691 (Table 3.3), against 79.3% and 0.682 for the RNN. The gated model is still ahead, but only by about 0.01 in both measures. A likely reason why the gap is small is that most reviews are short (the median is 25 words), so there is little long-range context for the gates to preserve.

**GRU and BiLSTM.** The GRU has the best macro-F1 and the BiLSTM the best accuracy. The difference comes almost entirely from the neutral class: the GRU finds 49.5% of the real neutral reviews and the BiLSTM 36.3%, but the GRU also labels more positive and negative reviews as neutral. This partly reflects how the neutral adjustment was chosen (Sections 3.3 and 3.5.1) and not only the networks themselves.

**Limits of the comparison.** The models differ in more than the type of network: tokenisation, layer sizes, pooling, reading direction and the neutral adjustment are not the same. Each model was also trained only once, so differences of about 0.01 could be due to chance. The results therefore show how these four implementations perform, not that one type of network is better in general.

**The neutral class** is the hardest for every model. A three-star review often mixes praise and criticism ("great screen but the battery is weak"), and customers do not use the stars consistently: some give three stars to a review that reads as positive, others four stars to a complaint. Part of the remaining error is therefore noise in the labels rather than a failure of the models.

## 3.7 Predictions for the other modules

We use the BiLSTM for the predictions that the other modules read, although the GRU has a slightly higher macro-F1 (0.705 against 0.694). These predictions are mainly used to compute the share of each sentiment per brand, so realistic shares matter more here than finding as many neutral reviews as possible. On the test set the BiLSTM predicts 10.0% neutral reviews and the GRU 14.1%, against a real share of 8.8%. The BiLSTM also has the higher accuracy (83.5% against 82.7%). Its weakness is that it predicts slightly too many negative reviews (29.0% against a real share of 27.0%), where the GRU is closer (26.2%).

The final BiLSTM predicts the sentiment of all 146,675 reviews (`python -m mi.sentiment.predict`), which takes about 1.5 minutes. The result, `results/sentiment_predictions.csv`, contains the review id, the predicted class and the model's confidence, and is used by the competitor analysis and the dashboard. On the test part of this file the accuracy is 83.5%, the same as in the evaluation above. The predictions contain 61% positive, 29% negative and 10% neutral reviews, close to the real proportions (64 / 27 / 9%).
