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

## What I have to check first

I have not measured anything yet. I will start with:

- how many contracts have no bid count;
- amounts too small or too large to be true;
- the delay between notification and publication;
- allowed columns that are often empty.


## Personal data

A supplier can be a private individual. The models use nothing about the supplier and I publish no name. Downloaded files stay on my machine and do not go into the repository.
