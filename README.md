# Verification of geometric interpretations of linear paraphrase operators

Code and results for the paper "Method for Verifying Geometric Interpretations of Linear Paraphrase Operators
in Sentence Embedding Spaces" (O. Mazurets, O. Barmak).

A linear operator fitted between the embeddings of sentences and of their paraphrases can be decomposed into
an orthogonal and a symmetric factor, and the rotation angle or the sign of the determinant can then be read
as properties of paraphrasing. The code checks whether such a reading is supported by the data. It

- fits a nested family of maps, from the identity to a ridge-regularised affine map, and evaluates every
  member on held-out pairs;
- builds reference pairs that contain no rotation by construction and computes the angle that estimation
  noise produces, by simulation and by a first-order expression;
- applies a decision rule of four checks (well-definedness, stability, difference from the references,
  split-half reproducibility with a predictive gain) to the action angle and to the sign of the determinant;
- validates the rule on synthetic pairs with a known answer;
- replicates the estimator of LAG-XAI (arXiv:2604.06086) and examines its reported angle and determinant.

## Contents

```
src/
  common.py                 paths, maps of the nested family, descriptors of the orthogonal factor
  prepare_data.py           download of the corpora, tables of pairs
  encode.py                 sentence embeddings
  nested_family.py          held-out fit, pairing conditions, angle against the number of pairs, residual scores
  complementarity.py        residual of the operator added to cosine similarity
  noise_angle.py            first-order prediction of the noise-induced angle
  constant_coordinates.py   numerically constant coordinates of the embeddings
  landscape.py              angle over the number of pairs and the dimension
  per_sentence_rotation.py  rotation of individual held-out sentences, with a planted rotation
  replicate_lagxai.py       replication of the LAG-XAI estimator
  decision_rule.py          the four checks on real and on synthetic pairs
  make_tables.py            tables of the paper
  make_figures.py           figures 2-9 of the paper
results/                    outputs of the scripts above; results/tables holds the tables
figures/                    figures 2-9
```

Figure 1 of the paper is a diagram of the method and is not produced by code.

## Data and encoders

| Corpus | Source | Parts used |
|---|---|---|
| MRPC | `nyu-mll/glue`, `mrpc` | training, validation |
| PIT-2015 | SemEval-2015 Task 1, copy in `geom-xai/Li-Affine-Paraphrase-Geometry` | training, development |
| PAWS | `google-research-datasets/paws`, `labeled_final` | samples of 10,000 and 4,000 pairs |
| QQP | `nyu-mll/glue`, `qqp` | samples of 12,000 and 4,000 pairs |

For PIT-2015 a pair is a paraphrase with at least three of five annotator votes and a non-paraphrase with at
most one; pairs with two votes are discarded. The official development part serves as the held-out set.

Encoders: `sentence-transformers/all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`,
`intfloat/multilingual-e5-small` (sentences carry the prefix `query: `),
`sentence-transformers/all-mpnet-base-v2`. All vectors are normalised to unit length.

The corpora and the embeddings are not stored in the repository; the first two scripts create them.
All random samples, permutations and resamples use the seed 20261129.

## Installation

Python 3.12 was used.

```
pip install -r requirements.txt
```

## Reproduction

Run the scripts from the `src` directory in this order:

```
python prepare_data.py
python encode.py
python nested_family.py
python complementarity.py
python noise_angle.py
python constant_coordinates.py
python landscape.py
python per_sentence_rotation.py
python replicate_lagxai.py
python decision_rule.py
python make_tables.py
python make_figures.py
```

`python nested_family.py --selftest` checks the estimators on synthetic data.

Approximate time on a laptop processor Intel Core i5-10210U (four cores, eight threads) without a graphics
accelerator: encoding 2.5 hours,
`nested_family.py` 15 minutes, `replicate_lagxai.py` 15 minutes, `decision_rule.py` one hour, every other
script under five minutes. `nested_family.py` and `decision_rule.py` store each finished combination of
encoder and corpus, so an interrupted run continues where it stopped; delete `results/parts` or
`results/decision` to recompute.

The repository already contains the results, so `make_tables.py` and `make_figures.py` can be run directly.
`make_tables.py` reads the tables of pairs for the corpus sizes and therefore needs `prepare_data.py` to have
been run. The figures use the fonts of the manuscript; where a font is not installed, matplotlib substitutes
its default.

## Decision rule

| Check | Angle | Sign of the determinant |
|---|---|---|
| 1. Well-definedness | within 0.01° under four random row orders | the same sign under four row orders; ratio of extreme singular values above d times machine epsilon |
| 2. Stability (group bootstrap) | coefficient of variation at most 0.10 | less frequent sign in at most 5 % of resamples |
| 3. Difference from the references | above the 97.5th percentile of both references | differs from the sign both references take in at least 95 % of simulations |
| 4. Reproducibility and predictive gain | smallest split-half value above the largest reference value; held-out gain of the orthogonal map with scale over shrinkage above zero | the same |

A descriptor that fails a check is labelled undefined, sample-dependent, not distinguished from the
references, or unconfirmed structure. The numbers of resamples, simulations and divisions are 200, 50 and 10
for 384-dimensional encoders and 100, 40 and 5 for the 768-dimensional one. All confidence intervals on test
pairs (AUC, gains in held-out R2) resample whole groups of test pairs that share a source sentence.

## Reference

The replicated study: O. Mazurets, O. Barmak, L. Bedratyuk, I. Krak. LAG-XAI: A Lie-Inspired Affine Geometric
Framework for Interpretable Paraphrasing in Transformer Latent Spaces. arXiv:2604.06086, 2026.

## License

MIT, see `LICENSE`.
