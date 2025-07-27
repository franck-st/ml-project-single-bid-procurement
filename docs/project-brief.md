# Project brief: ml-project-single-bid-procurement

This is my personal wrap-up project for L3 computer science (third year, 2024-2025). I work on it in June and July 2025. Repository: [franck-st/ml-project-single-bid-procurement](https://github.com/franck-st/ml-project-single-bid-procurement).

## The question

When a public buyer prepares a contract, they know its subject and a few features: the procedure, the duration, the price form. I want to see what can be estimated from that:

- the sector of the contract (CPV code), a multiclass classification;
- the order of magnitude of the amount, a regression;
- the risk of receiving only one bid, a binary classification with unbalanced classes;
- and a map of public purchases, unsupervised (PCA and k-means).

## Why this project

I want to reuse what I learned this year in a single data science project, from start to finish: real data, algorithms rewritten by hand, an honest evaluation and a small demo.

## Scope

I clean the data in SQL with DuckDB. I write the algorithms with NumPy and `scipy.sparse`, and tests compare them with scikit-learn. I keep a log of my experiments, with error bars. At the end, a static web demo shows the score and the words that weigh in it.

I leave out advanced deep learning, large language models, servers, APIs and cloud deployment. I will not draw any conclusion about favouritism: a single bid proves nothing on its own.


## The data

I use the [essential data of French public procurement, tabular format](https://www.data.gouv.fr/datasets/donnees-essentielles-de-la-commande-publique-consolidees-format-tabulaire), under Licence Ouverte 2.0 (the French open licence). Details are in the [data notes](data-notes.md).

The online file changes all the time, so I freeze it to be able to redo  the same computations. I keep the rows published on 31 May 2025 at the latest (`datePublicationDonnees`), and only the initial version of each contract (`modification_id = 0`).

The split follows the notification date:

- training: 2024;
- validation: January and February 2025;
- test: March and April 2025, opened only once.

I leave May 2025 out, because its publications are surely incomplete.

I measured the publication delay afterwards: 22 days in median but 193 days for the slowest tenth, as seen at the end of May 2025. So March and April are not complete either. I keep the split and it goes in the limits.

## Leakage rules

A model must only see what is known before the award. I work with an allow list, and anything not on it is excluded:

`objet`, `codeCPV`, `procedure`, `type`, `nature`, `dureeMois`, `formePrix`, `typesPrix`, `techniques`, `acheteur_categorie`, `acheteur_departement_code`, `acheteur_population`.

Three more precautions:

- To predict the sector, I remove `codeCPV`, and also `type`, which is derived from the CPV code.
- For the single-bid question, I don't use the amount. I also remove contracts awarded without advertising or competition, which have one bid by construction.
- A renewed contract often keep the same subject. So I also report scores on the texts never seen in training.

Everything that describes the supplier, subcontracting or a consortium stays out, as does `dureeRestanteMois`, which depends on today's date.

## What my courses bring

- Statistical learning: gradients and gradient descent, regression, perceptron, softmax, SVM, feature maps, overfitting, metrics, preprocessing, PCA, Bayes, trees, text processing, unsupervised learning.
- Probability: conditional probabilities and Bayes' rule, discrete and continuous distributions, expectation, asymptotic laws for confidence intervals.
- Algorithms: trees, sorting, complexity of what I write.
- Software engineering: UML use cases, black-box and white-box testing, fuzzing the tokenizer, version control.
- Databases: cleaning and checks in SQL, integrity constraints, views.
- Interface programming: for the demo, heuristics, Gestalt, Fitts's law, user-centred design.
- Law: data licence, database law, personal data 
- Information systems: where purchasing sits in a buyer's information system.
- English: the whole project is written in it.

## How I proceed

I go one step at a time: the documents and the architecture first, then the data, the evaluation protocol, the amount model, the sector model, the map, the single-bid model, the demo, and finally the test set.

If time remains, I will try an MLP, word2vec, EM or a kernel SVM. If I fall behind, I drop these options first, then I replace the web demo with a notebook.

## When I will call it a success
- Every model beats its naive baseline on the test set.
- My TF-IDF, PCA (up to sign) and naive Bayes give the same numbers as scikit-learn.
- My models trained by gradient descent are within one point of scikit-learn.
- A test fails if a forbidden column gets into a model.
- A single command reproduces all the results.
- The limits are written in the README.

## What could go wrong

The signal may be weak for the single-bid question and for the amount. In that case I judge the method, compare with the baselines and publish the scores as they are.

The data is dirty, especially the amounts and the bid counts. I will write the cleaning rules and test them. If the bid count is often missing, I will measure how often and state it in the limits.

A supplier can be a private individual, so I publish no supplier name.

## Repository layout

```text
README.md            overview, results, limits
EXPERIMENTS.md       experiment log
src/single_bid/ml/   algorithms written by hand
src/single_bid/data/ download, SQL cleaning, split
src/single_bid/export.py   model of the demo, in json
tests/               gradients, parity, no leakage
experiments/         one script per experiment, fixed seeds, run_all.py runs them all
web/                 static demo
docs/                brief, task analysis, data notes, architecture, maths, model card
```
