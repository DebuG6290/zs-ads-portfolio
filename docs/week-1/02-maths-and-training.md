# Lesson 2 · What does it mean to train a model?

**Goal:** Calculate a weighted score, linear-regression loss, one gradient step and a logistic probability. Explain how a model can fit the training set and still fail its exam.

## 1. Make a model you can calculate by hand

A **feature** is a numerical clue. Let x1 = 1 when the words “rash” and “after treatment” both appear. Let x2 = 1 when “before treatment” appears. Give a row the vector [x1, x2]. For teaching, choose weights [1.20, −0.70] and intercept −0.25.

**Score = x1 × 1.20 + x2 × (−0.70) − 0.25.** The multiplication and addition is the **dot product** between features and weights. The **intercept** is the score if all clues are zero.

| Fictional observation | Features | Score |
|---|---|---:|
| Rash appeared after treatment. | [1, 0] | 0.95 |
| Rash appeared before treatment. | [0, 1] | −0.95 |
| A schedule was recorded. | [0, 0] | −0.25 |
| Both phrases trigger. | [1, 1] | 0.25 |

Notice what the last case teaches. A simple weighted sum combines signals. It can miss which part of a sentence refers to which person. The actual project learns weights from labelled rows and builds a larger set of text features. Think of the input as a matrix: three observations by two features produces three scores.

## 2. Predict a number and measure the miss

For a fictional forecast in **hundreds of items**, say the line predicts ŷ = 1 + 0.8x. Here x is the latest visible count in hundreds. For x = 3, you predict 3.4 hundred, or 340 items. The slope is the estimated change in the prediction per unit of x. The intercept is the estimated prediction at x = 0 and should be interpreted with the data’s range in mind.

| Latest x | Actual y | Prediction ŷ | Residual y − ŷ |
|---:|---:|---:|---:|
| 1 | 2 | 1.8 | +0.2 |
| 2 | 3 | 2.6 | +0.4 |
| 3 | 3 | 3.4 | −0.4 |

- Mean absolute error (MAE) = (0.2 + 0.4 + 0.4) ÷ 3 = **0.333 hundred items**.
- Mean squared error (MSE) = (0.04 + 0.16 + 0.16) ÷ 3 = **0.12 squared hundred items**.
- **Ordinary least squares** chooses the coefficients that minimise the sum of squared residuals on training data. Squaring gives larger errors disproportionate influence. Forecast bias later uses predicted minus actual. State your sign convention.

![How absolute and squared losses grow](figures/losses.svg)

## 3. Walk through one gradient-descent update

A **gradient** is the slope of the loss with respect to the parameters. For one weight you can calculate an ordinary derivative. Let x = 2, actual y = 5 and starting w = 1. Predict wx with **half squared error**, L = ½(wx − y)².

| Step | Calculation | Meaning |
|---|---|---|
| Predict | 1×2 = 2 | The model undershoots. |
| Error | 2−5 = −3 | Prediction minus actual. |
| Loss | ½(−3)² = 4.50 | The objective to minimise. |
| Gradient | (wx−y)×x = −3×2 = −6 | Increasing w slightly goes downhill. |
| Update | 1−0.10×(−6) = **1.60** | Subtract the learning rate times the gradient. |
| Check | Prediction 3.2. Loss **1.62**. | This step reduces the loss. |

Why multiply by x again? Changing w changes the prediction at a rate of x. Changing the prediction changes loss at a rate equal to its signed error. The **chain rule** multiplies those two slopes. On many examples an optimiser can average gradients across a **batch**. One pass through the training examples is an **epoch**. A small learning rate can be slow. A large one can overshoot.

**Try an overshoot.** Set the learning rate to 1.0 instead of 0.10. The new w is 7, the prediction is 14 and the loss jumps to **40.5**. Even the right local direction can make the overall loss worse if the step is too large.

## 4. Make a binary prediction with logistic regression

Start with the same linear score z = w·x + b. Apply the **sigmoid** p = 1 ÷ (1 + exp(−z)). Here exp is e raised to a power. At z = 0, p = 0.50. With x = [1, 2], w = [0.6, −0.2] and b = −0.1, z = 0.10 and **p ≈ 0.525**. A cutoff at 0.50 flags it. A cutoff at 0.60 leaves it out. Moving the cutoff keeps the score and learned weights the same.

![A linear score and logistic probability](figures/sigmoid.svg)

**How it learns.** For a positive example, binary log loss is −ln(p). At p = 0.90 the loss is 0.105. At p = 0.10 the loss is 2.303. For a negative example use −ln(1−p). The loss penalises confident mistakes. A logistic score is log-odds under the model. For p = 0.80, odds are 4 and log-odds are ln(4) ≈ 1.386.

**How you check the probabilities.** Calibration asks whether rows scored near 0.80 are actually positive about 80% of the time on an appropriate sample. Models can have a similar ranked order and different probability scales. Class weighting and a shift in the population can affect calibration. Raw SVM margins, introduced next, have no direct probability scale.

## 5. Diagnose a model that fits poorly

| What you see | What it may mean | What you would try on validation |
|---|---|---|
| Training and validation are both weak | Underfitting or weak features | Add a clue with clear relevance or try a more flexible candidate. |
| Training improves and validation worsens | Overfitting or a split mismatch | Simplify the features or strengthen regularisation, then check group and date boundaries. |
| A few very large coefficients | Scale or correlated clues can influence weights | Check scales learned on train. Compare penalties and inspect examples. |

**L1 regularisation** adds a penalty related to the sum of absolute weights. Some can become exactly zero. **L2** penalises squared weights and generally shrinks them. **Parameters** such as coefficients are fitted from data. **Hyperparameters** such as the strength of the penalty are compared on validation. Bias and variance describe systematic error from restrictions and sensitivity to the particular training sample.

**Preview for Week 2.** Growth from 100 to 110 and from 1,000 to 1,100 has different absolute differences. Both have the same log ratio ln(1.10) ≈ 0.095. Learning changes on a log scale can help a model share patterns between differently sized series.

## 6. Pause and test yourself

1. Starting errors of 2 and 8. What are the absolute-loss and squared-loss ratios?
2. What is the positive log loss at z = 0?
3. Your model learns a useful rule, then the analyst changes the probability threshold. Which values need to be refitted?
4. Give a plain-English explanation of the learning rate and what a stronger L2 penalty is trying to accomplish.

**Answers.** (1) 4× absolute, 16× squared. (2) p = 0.50, so loss is ln(2) ≈ 0.693. (3) A new operating threshold can be applied to existing scores. Re-evaluate it using suitable validation data. (4) The learning rate controls how far a training update moves. A stronger L2 penalty discourages large coefficients and can help the model transfer.


[Week 1 contents](README.md)
