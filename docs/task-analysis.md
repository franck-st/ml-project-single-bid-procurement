# Task analysis

Before writing code, I note for each of my four questions what goes in, what comes out, how I measure and what I compare with. The naive baseline is the simplest answer I can think of, and a model has to beat it to be worth anything.

The split is the same everywhere (see the [project brief](project-brief.md)): I learn on 2024, I tune on January and February 2025, and I test only once on March and April 2025.

## Sector

Input: the subject text. Output: the CPV division, which is the first two digits of the code. The full code has far too many distinct values to start there.

I measure accuracy, and also macro F1 so that small sectors count as much as large ones. The baseline always answers the most frequent division.

## Amount

Input: the subject and the allowed columns. Output: the base-10 logarithm of the amount, because the order of magnitude is what I care about. An error of 1 means I am off by a factor of 10.

I measure the mean absolute error on this logaritm. The baseline always answers the training median.


## Single bid

Input: the allowed columns, without the amount. Output: a score between 0 and 1 for "only one bid received" (`offresRecues = 1`). Contracts with no bid count are left out of this question.

I expect single-bid contracts to be a minority. If so, accuracy would be misleading, since always answering "no" would already give a good number. So I measure the area under the precision-recall curve. The baseline gives the same score to every contract, and its area then equals the share of positive cases.

The decision threshold is chosen on the validation set, never on the test set.

## Map

There is no right answer to predict here.  Input: the subjects as TF-IDF vectors. Output: a position in two dimensions (PCA) and a cluster (k-means).

To judge the result, I read the heaviest words of each cluster and I check whether the clusters match the CPV divisions.
