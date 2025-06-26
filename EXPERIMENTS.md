# Experiments

One entry per experiment: what I ran, the numbers, what I take from it.


## 01 - first look at the data (experiments/e01_first_look.py)

Frozen data: 1 431 673 contracts, 268 920 in training after cleaning, 34 670 in validation.

- Single bid: 21.4 % of the training contracts (+- 0.2), once the direct awards are removed. So the classes are unbalanced, as expected.
- 17.5 % of the contracts have no bid count.
- acheteur_population is empty for 65.8 % of them (only towns have it).
- log10 of the amount: mean 5.11, std 0.71. Half of the contracts are around 100 k euros.
- 2.75 million words, 65 315 different ones, 37 % of them appear only once. Zipf exponent by maximum likelihood: 0.97, very close to 1.
- "lot" is the most common word, before "travaux".

Publication delay: median 22 days, 82 days at 75 %, 193 days at 90 % (first half of 2024, as seen end of May 2025).
That is long. March and April 2025 have about 15 000 contracts each, January had 20 000, so the test months
are surely not complete. I keep the split anyway, but the test set is biased towards buyers who publish fast.
It goes in the limits.


## 02 - baselines (experiments/e02_baselines.py)

Validation set, January and February 2025.

| task | naive | scikit-learn |
|---|---|---|
| sector, accuracy | 0.372 | 0.776 |
| sector, macro F1 | 0.012 | 0.534 |
| amount, MAE on log10 | 0.546 | 0.440 |
| single bid, average precision | 0.200 | 0.404 |

- Amount: alpha = 3 by 5-fold cross validation on 30 000 contracts (0.429 +- 0.004, alpha 1 gives 0.432, so not a big difference).
- Sector: the biggest division (45, construction) is 37 % of the contracts, that's why the naive accuracy is not so bad.
- The logistic regression had not converged at 300 iterations, I put 2000. Same AP at 3 digits.

My own models have to get close to the scikit-learn column.


## 03 - amount (experiments/e03_amount.py)

Ridge with alpha = 3, trained by my own gradient descent (Nesterov momentum, step = 1 / largest eigenvalue).
20 226 features: TF-IDF of the subject (20 000 words), one-hot categories, duration and population.

- 100 steps: MAE 0.453, 300 steps: 0.441, 1000 steps: 0.439. scikit-learn gives 0.440, so it's the same.
- Feature maps, 600 steps, with 95 % bootstrap intervals:

| features | MAE | interval |
|---|---|---|
| none | 0.4385 | 0.4343 - 0.4423 |
| polynomial degree 3 | 0.4386 | 0.4343 - 0.4425 |
| division x procedure | 0.4374 | 0.4333 - 0.4412 |
| both | 0.4372 | 0.4329 - 0.4411 |

The intervals overlap, so the feature maps do not really change anything.
I first got 0.444 with the polynomial: some durations are 110 standard deviations away, cubed it was huge
and the gradient descent was very slow (largest eigenvalue 42 instead of 10). Clipping at 3 fixed it.
