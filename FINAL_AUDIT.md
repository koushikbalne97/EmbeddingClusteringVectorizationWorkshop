# Lab 3 Final Independent Audit Corrections

**Student:** Koushik Balne
**Student number:** 9087547
**Audited starting commit:** `73847916e89fee08f98c54ce1528f5bb7ca1127e`

## Student identification and submission context

The final submission notebook and README identify Koushik Balne, student number 9087547. No individual-submission approval statement is made: the repository does not contain evidence of professor permission, and the submitted documentation does not claim it. Retain such a statement only if supported by an actual permission record.

The Fall 2025 professor-provided reference notebook is preserved. Brown Corpus attribution and its non-commercial licensing caveat remain in README. The optional Stanford GloVe file was not present, so pretrained-vector loading and coverage are not verified.

## Model artifact correction

The previously tracked 40,306-byte `saveModelSkipGram.bin` represented the short paragraph and did not match the described Brown model. The corrected notebook saves the full-Brown Skip-gram model locally and reloads it using `Word2Vec.load`. The generated artifact and serialization sidecars are excluded from Git; running the notebook recreates them.

Verified in the local Python 3.12.10 environment:

- Serialized vocabulary: 13,344 terms.
- Vector matrix: `(13344, 100)`.
- Reloaded `language` query neighbors: `archaic`, `beowulf`, `intelligible`, `languages`, `writings`, with cosine scores matching the trained model.
- Artifact generated locally at 11,139,963 bytes; it is intentionally not a tracked deliverable.

## Shared-query model comparison

The executed notebook selected `said`, present in both full-Brown Word2Vec models and the trained 400-term GloVe vocabulary. Actual top-five cosine neighbors were:

| Model | Top five neighbors and cosine scores |
|---|---|
| CBOW (13,344 terms, 100 dimensions) | replied (0.793), asked (0.759), answered (0.730), wrote (0.714), told (0.704) |
| Skip-gram (13,344 terms, 100 dimensions) | replied (0.639), yes (0.589), says (0.576), say (0.575), inquired (0.569) |
| GloVe (400 terms, 50 dimensions) | she (0.975), he (0.954), i (0.954), when (0.922), then (0.910) |

The lists reflect different learned neighborhoods, training signals, vocabulary sizes, and dimensions. Cosine magnitude does not establish model superiority. These are compact educational experiments, not quality benchmarks.

## GloVe validation and interpretation

The notebook validates inverse-distance co-occurrence weighting, repeated-word diagonal counts, sentence boundaries, matrix symmetry and finite values, finite embeddings, nonzero vector norms, and a finite-difference gradient on a small numerical example. The update gradients match the half-squared-error form of the weighted objective; the factor one-half cancels the factor two when differentiated. Reported values are average within-epoch training losses, with parameters changing during the epoch, rather than fixed-parameter objective evaluations.

In the recorded run, average loss changed from 0.2422 in epoch 1 to 0.0224 in epoch 20; output shape was `(400, 50)`. This indicates optimization progress only and does not prove semantic superiority or generalization.

## Notebook execution and dependencies

The final notebook was run from a restarted kernel with the Python 3.12.10 virtual environment. It contains 20 cells, including 9 code cells with execution counts 1 through 9. There are zero error outputs. Outputs include all three Brown clustering dendrograms, Word2Vec and GloVe results, validation checks, and the shared-query table. `pip check` reported no broken requirements.

Brown was downloaded by the notebook setup into project-local `nltk_data/` (ignored by Git). The run reported 55,820 usable sentences and 980,770 alphabetic tokens. The generated local model was independently reloaded and inspected as above.

## Repository and fresh-clone verification

The expected repository URL is `https://github.com/koushikbalne97/EmbeddingClusteringVectorizationWorkshop.git`; the user reports that ChatGPT independently confirmed it is public. The project uses root-relative paths. The model and local Brown download are generated locally and ignored by Git; the notebook recreates the model and, if needed, the dataset. Three dendrogram PNG files remain tracked and notebook outputs embed the plotted figures.

Fresh-clone test: **PASS**. The published implementation commit `9046af03db2838c6d48e81147d9a1afb467e4c33` was cloned from `origin/main` into a new temporary directory (`Lab3FreshClone_9087547_20261210`). A separate Python 3.12.10 virtual environment was created; `requirements.txt` installed successfully and `pip check` reported no broken requirements. Brown downloaded into that clone's own project-local `nltk_data/`. All 9 code cells executed from the first cell to the last, with counts 1-9 and zero error outputs.

The clone reproduced 55,820 usable Brown sentences, 980,770 alphabetic tokens, 13,344 x 100 Word2Vec vectors, 400 x 50 GloVe vectors, and the same `said` query top-five lists and cosine values shown above. The full-Brown model reloaded successfully and the model plus three figures were regenerated. The clone model file differed in serialized file size by 19 bytes from the original run; vocabulary, dimensions, representative similarities, and printed results matched. No files from the source workspace were used. Notebook execution changed only execution timestamp metadata in the clone's notebook; generated local corpus/model artifacts were ignored as documented.

## Remaining scope limits

- Optional Stanford pretrained GloVe parsing and coverage remain untested because that external vector file is absent.
- Brown Corpus is the selected knowledge corpus because the professor checklist does not identify a specific corpus.
- Similarity values depend on preprocessing, seed, corpus and model dimensions; the models are demonstrations, not controlled comparisons.
