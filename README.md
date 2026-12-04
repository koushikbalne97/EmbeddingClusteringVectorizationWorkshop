# Embeddings, Clustering & Vectorization Workshop

## Project overview

This project is a Jupyter notebook workshop on word tokenization, Word2Vec embeddings, word similarity, Brown Corpus co-occurrence patterns, hierarchical clustering, and pretrained GloVe vectors.

## Learning objectives

- Tokenize and normalize text for a simple NLP workflow.
- Train Word2Vec models using CBOW and Skip-gram, retrieve word vectors, and inspect similar words.
- Build a word vocabulary and co-occurrence matrix from a Brown Corpus subset.
- Apply hierarchical clustering and interpret a dendrogram.
- Load pretrained GloVe vectors and compare count-based and predictive embedding approaches.
- Explain implementation choices and limitations in notebook Markdown.

## Technologies

- Python 3.12.10
- Jupyter Notebook through the VS Code Jupyter extension
- NLTK, Gensim, NumPy, SciPy, Matplotlib, and IPython kernel support

Dependency versions recorded from the existing `.venv` are listed in [`requirements.txt`](requirements.txt). They have not been installed or changed as part of this review.

## Data and sources

- **Word2Vec example:** one short NLP paragraph is embedded directly in the notebook and tokenized in lowercase.
- **Brown Corpus:** the notebook loads the first 50 sentences through NLTK's `brown` corpus reader. The corpus is a separate clustering example, not the training text for the Word2Vec models.
- **GloVe:** the notebook expects the pretrained 50-dimensional file at `glove.6B.50d/glove.6B.50d.txt`. The professor's notebook points to [Stanford's GloVe 6B archive](http://nlp.stanford.edu/data/glove.6B.zip). The expected local file is not present in this project folder. No dataset license is asserted here because one is not specified in the project instructions reviewed.

## Team

Team member names need confirmation before submission. The assignment instructions say teams of two, while the supplied names contain three people, so the names are not listed here.

## Project structure

```text
.
├── EmbeddingClusteringVectorizationWorkshop_Fall2025.ipynb
├── README.md
├── requirements.txt
├── saveModelSkipGram.bin        # existing saved Skip-gram model
├── .gitignore
├── .venv/                       # local Python environment; ignored by Git
├── nltk_data/                   # local downloaded NLTK resources; ignored by Git
└── glove.6B.50d/                # external pretrained data; not present and ignored by Git
```

The professor's submission checklist names the notebook `EmbeddingClusteringVectorizationWorkshop.ipynb`; the current file has a `_Fall2025` suffix. Confirm the required submitted filename before submission.

## Setup

Use Python 3.12.10 and the project virtual environment. In PowerShell, create and activate it if needed, then install the listed dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

In VS Code, open the notebook and select the `.venv (Python 3.12.10)` kernel. The assignment's NLTK resources can be downloaded into the project-local `nltk_data` folder with:

```powershell
python -m nltk.downloader -d nltk_data punkt punkt_tab brown
```

Cell 6 also attempts to download `punkt` and `punkt_tab` with `force=True`. Its saved output includes an access-denied warning for the `punkt_tab` temporary file, so check the downloads complete before relying on a fresh run.

For the pretrained GloVe section, obtain the Stanford archive linked above, extract it, and place `glove.6B.50d.txt` in `glove.6B.50d/`. This large external data is excluded from Git; do not commit a duplicate copy.

## Run the notebook

Open `EmbeddingClusteringVectorizationWorkshop_Fall2025.ipynb` in VS Code, select the `.venv (Python 3.12.10)` kernel, and execute the cells in order. The Brown Corpus must be available to NLTK, and the GloVe file must be in the expected path before running the GloVe loading cell. The notebook has not been rerun as part of this review.

## Key implementation details

- CBOW is trained with Gensim `Word2Vec` using the default `sg=0`; Skip-gram uses `sg=1`. Both use 100-dimensional vectors, window 5, `min_count=1`, and 4 workers.
- The notebook retrieves the vector for `natural` and calls Gensim's `most_similar`, which ranks vectors by cosine similarity.
- Brown Corpus processing uses a window size of 2 to build a vocabulary-indexed co-occurrence matrix. SciPy Ward linkage then clusters the matrix rows (word context profiles), and Matplotlib displays a dendrogram. This is hierarchical clustering over Brown Corpus co-occurrence profiles, not the Brown clustering algorithm described in some surrounding Markdown.
- The GloVe code loads existing 50-dimensional pretrained vectors for words in the notebook token list into an embedding matrix. It does not train a GloVe model from the notebook corpus.
- The Skip-gram cell reads the variable `word`, which is set to `"natural"` in the earlier CBOW vector retrieval cell. Execute that defining cell before the Skip-gram cell in a fresh or restarted kernel.

## Talking points

- **CBOW and Skip-gram:** CBOW predicts a target word from its context; Skip-gram predicts context words from a target word. The notebook selects Skip-gram with `sg=1`.
- **Embeddings and dimensions:** each Word2Vec word is represented by 100 learned values; the loaded GloVe vectors have 50 values.
- **Cosine similarity:** `most_similar` compares embedding directions and returns the nearest words by cosine similarity.
- **Brown Corpus vocabulary:** the vocabulary is the sorted set of unique lowercased words found in the first 50 Brown sentences.
- **Co-occurrence matrix:** each matrix cell counts word pairs within a two-token window, excluding the word's own position.
- **Hierarchical clustering and dendrogram:** Ward linkage merges similar context-profile rows; the dendrogram shows the merge hierarchy and distances. This implementation is not Brown's original clustering algorithm.
- **GloVe and Word2Vec:** GloVe learns from global co-occurrence statistics; Word2Vec learns by predicting local context. This notebook loads pretrained GloVe vectors, while its Word2Vec examples train on the short sample paragraph, so the comparison is illustrative rather than a controlled evaluation on identical corpora.

## Expected outputs

When the required resources are available and cells run successfully, the notebook displays 100-dimensional CBOW and Skip-gram vectors for `natural`, lists of similar words for each model, a Brown Corpus dendrogram, and a 50-dimensional GloVe embedding row. Similar-word rankings and vector values can vary with model training and environment; this README does not claim a fresh execution result.

## Submission notes

The assignment asks for a public GitHub repository named `EmbeddingClusteringVectorizationWorkshop`, a README, notebook Markdown with meaningful talking points, and submission of the repository URL. This local folder currently has no Git repository or remote configured. Confirm the team size/names and notebook filename, supply the missing GloVe file if the GloVe cell is required for review, and initialize/configure Git before pushing. No repository was created and nothing was pushed.
