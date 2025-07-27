# Data notes

I work on the essential data of French public procurement (DECP), which public buyers publish under the order of 22 December 2022. I use the [consolidated tabular version](https://www.data.gouv.fr/datasets/donnees-essentielles-de-la-commande-publique-consolidees-format-tabulaire), which gathers several sources and is released under Licence Ouverte 2.0.

## Several rows per contract

One contract can take several rows: one per supplier, and more at each modification, such as an amendement. I keep `modification_id = 0`, then a single row per `uid`. Without this, a contract with several suppliers would count several times.

## Main columns

- `objet`: the text describing the contract, in French. It is sometimes cut at 256 or 1,000 characters.
- `codeCPV`: the purchase category in the European Common Procurement Vocabulary.
- `montant`: in euros, excluding tax. It is a fixed price or an estimated maximum, so not necessarily what will be paid.
- `offresRecues`: the number of bids received, irregular ones included.
- `dateNotification` : used to split the sets.
- `datePublicationDonnees`: used to freeze the data.

The columns the models are allowed to see are listed in the [project brief](project-brief.md).

## Cleaning rules

- subject shorter than 5 characters, or hidden ("Donnée protégée"): the row is dropped;
- amount under 1,000 euros or over 100 million: left empty;
- duration outside 1 to 120 months, bid count outside 1 to 100: left empty;
- CPV division that does not exist: the code is left empty;
- price type and technique written in several ways: put in the same form.

## What I found in the 2024 contracts

- 17.7 % have no bid count.
- 3.8 % have no usable amount.
- Publication takes time: median 22 days, but 193 days for the slowest tenth (first half of 2024).
- The population of the buyer is empty for 65.5 % of them.

In the whole file, about 3 700 contracts have a notification date after 31 May 2025, which is impossible for rows published before.
They fall outside the three sets, so I leave them.


## Personal data

A supplier can be a private individual. The models use nothing about the supplier and I publish no name. Downloaded files stay on my machine and do not go into the repository.
