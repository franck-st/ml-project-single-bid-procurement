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


## 04 - sector (experiments/e04_sector.py)

Only the subject (TF-IDF, 20 000 words), 45 CPV divisions, 267 541 training contracts.

| model | accuracy | 95 % interval | macro F1 |
|---|---|---|---|
| always 45 (construction) | 0.372 | | 0.012 |
| scikit-learn (SGD, log loss) | 0.776 | | 0.534 |
| averaged perceptron, 5 epochs | 0.769 | 0.765 - 0.772 | 0.534 |
| my softmax | 0.776 | 0.772 - 0.780 | 0.535 |
| my linear SVM | 0.766 | 0.762 - 0.769 | 0.491 |

- Softmax and SVM started lower (0.754 and 0.733) because the steps were too small. With tf-idf the
  gradient is tiny, a step of 50 for softmax and 5 for the SVM works (tried on 50 000 contracts).
- The perceptron is the fastest (22 s, softmax 200 s).
- The macro F1 is low compared to accuracy: the small divisions are badly predicted.


## After the fix: 01 to 04 run again

Some buyers hide the subject and write "Donnée protégée" instead. There were about 2 500 of them in training,
they are dropped now. Training goes from 268 920 to 266 368 contracts, validation from 34 670 to 34 237.
The entries above keep their old numbers, here are the new ones:

| | before | now |
|---|---|---|
| sector accuracy, naive | 0.372 | 0.374 |
| sector accuracy, scikit-learn | 0.776 | 0.783 |
| sector accuracy, perceptron | 0.769 | 0.778 |
| sector accuracy, softmax | 0.776 | 0.780 |
| sector accuracy, SVM | 0.766 | 0.776 |
| amount MAE, scikit-learn | 0.440 | 0.440 |
| amount MAE, my gradient descent (1000 steps) | 0.439 | 0.439 |
| single bid AP, naive | 0.200 | 0.202 |
| single bid AP, scikit-learn | 0.404 | 0.406 |

- The sector scores go up a bit: nobody can guess a sector from "Donnée protégée".
- Macro F1 is now 0.539 for scikit-learn, 0.543 perceptron, 0.536 softmax, 0.499 SVM.
- My three sector models are within one point of scikit-learn in accuracy. The SVM is still behind in macro F1.
- Feature maps on the amount: still no real difference.


## 05 - map (experiments/e05_map.py)

TF-IDF on 2 000 words only, 265 153 training contracts. PCA from the covariance matrix, then k-means with k = 20.

- The first two components explain 1.3 % and 1.1 % of the variance. So the map (docs/map.png) is a very rough picture, two points close on it can be far apart in reality.
- Purity 0.506: half of the contracts are in the main CPV division of their cluster.
- Some clusters are easy to name: joinery (95 % in division 45), control missions (71), green spaces (77),
  maintenance (50), architects and project management (71).
- One cluster holds 84 994 contracts, a third of the total, with words like amenagement, realisation, marche.
  k-means puts there everything it can't tell apart.
- kNN (k = 5, 50 000 examples, tested on 5 000 validation contracts): 0.638. Far from softmax (0.780), but it has less words and fewer examples.


## 06 - single bid (experiments/e06_single_bid.py)

All the allowed columns (no amount), awards without advertising removed: 205 884 training contracts, 27 835 in validation.

| model | average precision | 95 % interval |
|---|---|---|
| same score for everyone | 0.202 | |
| scikit-learn, logistic regression | 0.406 | |
| naive Bayes, alpha = 0.1 | 0.354 | 0.344 - 0.367 |
| decision tree, depth 8, no text | 0.322 | 0.311 - 0.334 |
| logistic regression with my softmax | 0.408 | 0.394 - 0.418 |

- Naive Bayes is clearly behind. I guess the independence assumption hurts: procedure, price form and techniques are very linked.
- The tree does not see the subject and still reaches 0.32, so the other columns already tell something.
- Softmax with 2 classes is a logistic regression. Here the step is 2 and not 50 like for the sector, because the one-hot columns make the vectors much longer.
- 95 % of the validation subjects never appear word for word in training, and the AP on those is 0.401. So it is not only renewed contracts being memorised.
- Best F1 threshold: 0.21, precision 0.33, recall 0.61. Two alerts out of three are wrong, the signal is weak.
- Words that push towards a single bid: reserve, solutions, marque, deneigement, subsequent. Towards competition: construction, statutaires,
  desamiantage, extincteurs. "reserve" is probably the reserved lots, "marque" a brand written in the subject.

I keep the logistic regression for the demo and the test.


## 07 - demo (experiments/e07_export_demo.py)

While building the form of the demo I saw two things in the lists: the same price type written in several ways
("Définitif Actualisable" and "Définitif actualisable"), and sectors like "00" that don't exist.
Fixed in clean.sql (about 1 000 wrong CPV codes in training), then I ran 02, 03 and 06 again:

| | before | now |
|---|---|---|
| amount MAE, scikit-learn | 0.440 | 0.440 |
| amount MAE, my ridge with both feature maps | 0.4372 | 0.4373 |
| single bid AP, scikit-learn | 0.406 | 0.405 |
| single bid AP, naive Bayes | 0.354 | 0.354 |
| single bid AP, tree depth 8 | 0.322 | 0.316 |
| single bid AP, my logistic regression | 0.408 | 0.405 |

- The tree loses a bit, the others hardly move. Best threshold is now 0.20 (precision 0.32, recall 0.63).
- The demo is a static page (web/). The model is a 550 KB JSON file and the score is computed in JavaScript,
  tests/test_demo.py checks it gives the same number as Python.


## 08 - test set (experiments/e08_test.py)

Everything run again from the data with experiments/run_all.py (about 20 minutes), and the test set
(March and April 2025) used for the first time. Nothing was changed after seeing it.

Since entry 07, two fixes: with ties, the line kept for a contract changed from one run to the other,
and so did the order of words with the same count. A few validation scores moved by some thousandths,
the threshold went from 0.20 to 0.23, and k-means found other clusters (purity 0.462 and not 0.506,
still with one big catch-all cluster of 82 751 contracts).

Sector, 30 395 contracts, 96 % with a subject never seen:

| model | accuracy | 95 % interval | macro F1 | new subjects only |
|---|---|---|---|---|
| naive | 0.390 | 0.384 - 0.396 | 0.012 | 0.388 |
| scikit-learn | 0.785 | 0.780 - 0.790 | 0.563 | 0.782 |
| perceptron | 0.782 | 0.777 - 0.787 | 0.563 | 0.778 |
| softmax | 0.786 | 0.781 - 0.791 | 0.560 | 0.782 |
| SVM | 0.776 | 0.772 - 0.782 | 0.523 | 0.773 |

Amount, 29 745 contracts, MAE on log10:

| model | MAE | 95 % interval | new subjects only |
|---|---|---|---|
| naive | 0.545 | 0.540 - 0.550 | 0.546 |
| scikit-learn | 0.426 | 0.421 - 0.430 | 0.428 |
| my ridge | 0.425 | 0.420 - 0.429 | 0.426 |
| my ridge, feature maps | 0.422 | 0.417 - 0.425 | 0.423 |

Single bid, 24 829 contracts, 19.6 % with one bid:

| model | average precision | 95 % interval | new subjects only |
|---|---|---|---|
| naive | 0.196 | 0.192 - 0.200 | 0.193 |
| naive Bayes | 0.360 | 0.349 - 0.373 | 0.344 |
| decision tree | 0.335 | 0.322 - 0.345 | 0.320 |
| scikit-learn | 0.403 | 0.392 - 0.416 | 0.386 |
| my logistic regression | 0.405 | 0.393 - 0.417 | 0.389 |

- Every model beats its naive baseline, and my gradient descent models are within one point of scikit-learn.
- The scores are close to the validation ones, so I did not fit the validation set too much.
- Threshold 0.23, chosen on validation: precision 0.33, recall 0.55. One alert out of three is right.
- 0.42 on log10 means the amount is typically wrong by a factor 2.6. An order of magnitude, no more.
