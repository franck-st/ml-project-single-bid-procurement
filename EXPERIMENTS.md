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
