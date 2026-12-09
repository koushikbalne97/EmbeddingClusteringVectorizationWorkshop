# Lab 3: Embeddings, Clustering & Vectorization Workshop

## Overview

This Python 3.12.10/Jupyter assignment demonstrates a text preprocessing pipeline, CBOW and Skip-gram Word2Vec, three Brown Corpus clustering experiments, count-based GloVe training, and an optional pretrained Stanford GloVe comparison. The submission notebook includes successful execution outputs and three dendrograms.

The NLTK Brown Corpus is the relevant multi-genre English corpus used for the full-corpus Word2Vec and count-based GloVe experiments. The original short paragraph remains as a small tokenizer and Word2Vec demonstration.

## Team members

- Team member 1: **[NEEDS STUDENT INPUT: full name and student ID]**
- Team member 2: **[NEEDS STUDENT INPUT: full name and student ID]**

The professor specifies teams of two. Replace these placeholders with the actual team members' names and IDs before submission. No names or IDs have been invented.

## Dataset

The Brown Corpus is a collection of American English texts spanning multiple genres. This project loads it through NLTK's `brown` corpus reader. See the [NLTK Brown Corpus documentation](https://www.nltk.org/book/ch02.html) and the [NLTK Brown data package](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/brown.zip).

**License and use:** NLTK's Brown package metadata lists the corpus as usable for non-commercial purposes. This is not a public-domain or unrestricted open-source license; consult the original corpus terms for use beyond this educational, non-commercial assignment. See [NLTK's package index](https://github.com/nltk/nltk_data/blob/gh-pages/index.xml) and [dataset license summary](https://github.com/nltk/nltk_data/blob/gh-pages/DATASET-LICENSES.md). Downloaded corpus files are stored locally under `nltk_data/` and excluded from Git.

## Learning objectives

- Collect and normalize text, tokenize it, and inspect how preprocessing changes vocabulary.
- Train CBOW and Skip-gram and compare cosine-neighbor results.
- Construct positional-window co-occurrence matrices.
- Apply Ward hierarchical clustering with Euclidean distance.
- Train count-based GloVe with the weighted least-squares objective.
- Distinguish locally trained vectors from pretrained Stanford vectors.

## Project files

- `EmbeddingClusteringVectorizationWorkshop.ipynb` - completed submission notebook with saved outputs.
- `EmbeddingClusteringVectorizationWorkshop_Fall2025.ipynb` - original professor-provided reference; preserved with pre-existing workspace modifications.
- `README.md` - project, dataset, setup, and team information.
- `FINAL_AUDIT.md` - comparison against the professor checklist.
- `requirements.txt` - pinned Python dependencies.
- `saveModelSkipGram.bin` - saved full-Brown Skip-gram model.
- `figures/brown_corpus_dendrogram.png` - clustering Experiment A, all original tokens.
- `figures/brown_corpus_first50_top25_dendrogram.png` - clustering Experiment B, top 25 alphabetic words.
- `figures/brown_corpus_full_top40_dendrogram.png` - clustering Experiment C, full usable corpus/top 40.

## Setup and execution (PowerShell)

Use Python 3.12.10 from the project root:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Open the project in VS Code, select the `.venv` Python 3.12.10 kernel, and choose **Restart Kernel and Run All Cells**. The setup cell checks the project-local `nltk_data` folder and downloads Brown only if it is missing; initial setup requires network access.

## Implementations

### Document collection, tokenization, and normalization

The short sample paragraph is treated as a one-document collection. A lowercase alphabetic regular-expression tokenizer splits it into tokens and removes punctuation. Full-corpus Word2Vec and GloVe use lowercased alphabetic Brown tokens with sentence boundaries retained. Clustering Experiment A intentionally keeps punctuation because the original professor exercise includes every token. These preprocessing choices change vocabulary and positional context counts.

### Word2Vec

The short paragraph runs both CBOW and Skip-gram with 100 dimensions, window 5, minimum count 1, and a fixed seed. This demonstrates the predictive workflow but is too small for strong semantic conclusions. As additional knowledge-corpus work, both architectures train separately on the full Brown Corpus with matched settings: 100 dimensions, window 5, minimum count 5, 10 epochs, seed 42, and one worker. The notebook prints vectors and cosine-ranked neighbors and saves the full-Brown Skip-gram model.

### Brown Corpus clustering

All three experiments use a positional context window of 2 and SciPy Ward linkage using Euclidean distance between word context-count rows. They are standard hierarchical clustering, not the original Brown clustering algorithm.

| Experiment | Corpus and preprocessing | Vocabulary | Matrix | Figure |
|---|---|---|---|---|
| A - Original exercise | First 50 sentences; lowercase all tokens; retain punctuation | All unique tokens, sorted; 478 in the installed corpus | 478 x 478 | `figures/brown_corpus_dendrogram.png` |
| B - Additional experiment | Same first 50 sentences; top frequent alphabetic words with alphabetical tie-breaking | 25 words | 25 x 25 | `figures/brown_corpus_first50_top25_dendrogram.png` |
| C - Expanded experiment | Full usable Brown Corpus; lowercase alphabetic tokens; sentences with at least two tokens | 40 frequent words with alphabetical tie-breaking | 40 x 40 | `figures/brown_corpus_full_top40_dendrogram.png` |

For each center token, the matrix counts in-vocabulary tokens up to two positions away in the same sentence, symmetrically. Repeated words can contribute to the diagonal. Dense matrices scale as V x V, and hierarchical clustering computes pairwise distances among the V row profiles. Experiment A's complete vocabulary has 478 items in this installed corpus; the notebook derives the count instead of forcing it and reports a mismatch if the local Brown data differs. Its tree is dense, while B is a readable reduced-vocabulary view. Counts are frequency-sensitive and the trees are exploratory.

### Count-based GloVe

The notebook builds a weighted positional co-occurrence matrix from full Brown sentences, capped at 400 words. It trains target vectors, context vectors, and biases with seeded NumPy SGD and AdaGrad using the weighted least-squares objective over positive co-occurrence entries:

$$
J = \sum_{i,j} f(X_{ij})\left[\mathbf{w}_i^\top\widetilde{\mathbf{w}}_j + b_i + \widetilde{b}_j - \log(X_{ij})\right]^2
$$

where `f(x)=min((x/x_max)^alpha,1)`. The final local embedding is target plus context vectors. The notebook reports training loss and demonstrates cosine neighbors; lower training loss alone does not establish semantic generalization.

### Optional pretrained Stanford GloVe

The optional loader checks for `glove.6B.50d/glove.6B.50d.txt`, validates 50-dimensional vectors, uses deterministic vocabulary ordering, and reports coverage/OOV words. If the file is missing, the notebook reports the relative path without failing. Stanford vectors are pretrained external data and do not replace the locally trained count-based model. The file was absent during validation; actual pretrained loading and coverage remain unverified.

## Expected outputs

Running all cells prints short-sample and full-Brown Word2Vec results, matrix checks for Experiments A/B/C, GloVe loss/vector dimensions/neighbors, and optional pretrained-file status. It saves the model and all three PNGs listed above; the notebook embeds the three dendrogram images in its outputs.

## GitHub submission requirements

The professor's checklist requires a **public** repository named exactly `EmbeddingClusteringVectorizationWorkshop`, with the submission notebook and README, plus team identification. The configured remote currently points to `koushikbalne97/EmbeddingClusteringVectorizationWorkshop_Fall2025`, which does not match the required repository name. Repository visibility was not verified. The repository/remote should be corrected only after review and approval; no GitHub settings were changed here.
