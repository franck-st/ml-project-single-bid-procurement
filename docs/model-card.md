# Model card: single-bid risk

This is the model behind the demo. It comes from a training project, read the limits before trusting the number.

## Model

Logistic regression written by hand (my softmax with two classes), mini batch gradient descent, step 2, 30 epochs.

It is trained on contracts notified in 2024 and published by 31 May 2025, with a known bid count, leaving out awards without advertising or competition. The data is the DECP, under Licence Ouverte 2.0.

Inputs: TF-IDF of the subject (20 000 words), CPV division, procedure, type, nature, price form, price type, technique, buyer category and department, duration, town population. Nothing known only after the award, nothing about the supplier.

Output: a number between 0 and 1. From 0.23 (best F1 on validation) the demo says it is above the alert threshold.

## Results on the test set

March and April 2025, 24 829 contracts, 19.6 % of them with a single bid.

- average precision 0.405 (95 % interval 0.393 - 0.417), a random order would give 0.196;
- on subjects never seen in training: 0.389;
- at the threshold: precision 0.33, recall 0.55, one contract out of three gets an alert.

## Not for

- Accusing a buyer or a company. A single bid has many normal reasons: few local suppliers, a brand, a reserved lot.
- Any automatic decision, two alerts out of three are wrong.

## Limits

- French subjects only.
- March and April are not complete, because of the publication delay.
- The bid count is missing for 17.7 % of the contracts, and can be wrong for others.
- Trained on 2024, not checked on other years.

## Where it could fit

In the purchasing tool of a buyer, before a tender is published: a warning that invites to read the wording or the lots again. A hint, nothing more.
