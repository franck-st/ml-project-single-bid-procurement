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
