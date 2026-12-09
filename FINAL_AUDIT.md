# Lab 3 Final Audit

## Source of requirements

The uploaded professor-provided notebook `EmbeddingClusteringVectorizationWorkshop_Fall2025(1).ipynb` was reviewed, including the final workshop instructions and submission checklist. Those final Markdown cells are authoritative for the professor requirements below. The Fall 2025 reference notebook's pre-existing workspace modifications were preserved; it was not modified in this review.

The checklist refers to a "knowledge corpus" but does not name a particular dataset. The submission uses the NLTK Brown Corpus for full-corpus Word2Vec and count-based GloVe.

## A. Professor's required workshop and submission components

The professor requires a document collection, tokenizer, normalization pipeline, Word2Vec predictive model and count-based GloVe model using a knowledge corpus, Markdown explanations for major steps, a Word2Vec-versus-GloVe comparison table, a README documenting dataset and team information, and a public GitHub repository with the exact required name.

### Requirement verification

| Requirement | Where it appears in the submission | Verification evidence | Status |
|---|---|---|---|
| Document collection | Notebook cell 4: short paragraph collected as `sample_text`; full Brown sentences loaded in cell 2 | Both sample and corpus paths are present; saved model outputs show successful runs | PASS |
| Tokenizer | Notebook cell 4: `re.findall(r"[a-z]+", sample_text.lower())` | Code tokenizes the sample paragraph into alphabetic tokens | PASS |
| Normalization pipeline | Notebook cells 1, 2, and 4 | Markdown describes lowercase normalization and corpus-specific punctuation handling; code lowercases Brown tokens and the sample | PASS |
| Word2Vec predictive model using the knowledge corpus | Notebook section 2, cell 4: CBOW and Skip-gram on full Brown Corpus; short paragraph retained as a demonstration | Saved output shows both full-Brown models with 100-dimensional vectors and similar-word results | PASS |
| Count-based GloVe using the knowledge corpus | Notebook section 4, cell 13 | Brown co-occurrence counts train target/context vectors and biases; saved output shows 400 x 50 vectors and weighted loss falling from 0.4843 to 0.0448 | PASS |
| Markdown explanations and coding talking points | Notebook sections 1-6 | Covers tokenization/normalization choices, CBOW versus Skip-gram, co-occurrence windows, vocabulary and pairwise complexity, Ward versus Brown clustering, GloVe objective/training, pretrained vectors, and experiment limitations | PASS |
| Word2Vec versus GloVe comparison table in corpus context | Notebook section 6 | Table compares training signal, Brown data, vector dimensions, similarity output, and interpretation limits | PASS |
| README dataset description | `README.md`, Dataset section | Describes the NLTK Brown Corpus as multi-genre American English text | PASS |
| README dataset link and license information | `README.md`, Dataset section | Links to [NLTK Brown Corpus documentation](https://www.nltk.org/book/ch02.html), the [Brown package](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/brown.zip), and [NLTK package license metadata](https://github.com/nltk/nltk_data/blob/gh-pages/index.xml); records non-commercial use terms | PASS |
| README team member names | `README.md`, Team members section | Two clearly marked name/student-ID placeholders remain | NEEDS STUDENT INFORMATION |
| Public GitHub repository named exactly `EmbeddingClusteringVectorizationWorkshop` | Professor final checklist; configured `origin` remote | Existing repository name is `EmbeddingClusteringVectorizationWorkshop_Fall2025`; public visibility could not be independently verified | NOT VERIFIED |
| Submission notebook and README | Workspace root | `EmbeddingClusteringVectorizationWorkshop.ipynb` and `README.md` are present | PASS |

**GitHub action remaining:** the required repository name differs from the configured remote. Confirm the destination and obtain approval before creating/renaming a repository or changing the remote. Public visibility is not verified. No GitHub settings were changed.

**Team action remaining:** provide the actual two team members' full names and student IDs, then replace the README placeholders. No personal information was invented.

## B. Additional work included in the submission

These experiments and checks are preserved additions; they are not listed as required components in the professor's final submission checklist.

- **Original 478-token clustering reproduction:** first 50 Brown sentences; lowercase all tokens and retain punctuation; sorted vocabulary of all unique tokens; window 2; matrix 478 x 478; SciPy Ward linkage with Euclidean distance.
- **First-50/top-25 clustering experiment:** same first 50 sentences; top 25 alphabetically tie-broken frequent alphabetic tokens; matrix 25 x 25.
- **Full-corpus/top-40 clustering experiment:** full usable Brown Corpus; top 40 frequent words; matrix 40 x 40.
- **Three dendrograms:** `figures/brown_corpus_dendrogram.png`, `figures/brown_corpus_first50_top25_dendrogram.png`, and `figures/brown_corpus_full_top40_dendrogram.png`.
- **Short-paragraph Word2Vec demonstration:** CBOW and Skip-gram retained as a small pipeline example.
- **Additional full-Brown Word2Vec experiment:** separate CBOW and Skip-gram models trained on Brown Corpus.
- **Validation and reproducibility checks:** sorted vocabulary construction, matrix symmetry and dimensions, positional-window boundary checks, reference-loop comparison for Experiment A, Ward linkage dimensions, fixed random seeds where practical, and saved notebook outputs.

### Technical verification evidence

| Check | Evidence | Status |
|---|---|---|
| Experiment A vocabulary and matrix | 478 unique lowercased tokens including punctuation; 478 x 478 matrix; symmetric counts; direct reference-loop assertion passes | PASS |
| Experiment B matrix | 25 x 25; symmetric co-occurrence counts; window 2 | PASS |
| Experiment C matrix | 40 x 40; symmetric co-occurrence counts; window 2 | PASS |
| Word2Vec models and similarities | Short-sample and full-Brown CBOW/Skip-gram each produced 100-dimensional vectors and cosine neighbors | PASS |
| Count-based GloVe vectors and loss | 400 x 50 vectors; weighted loss decreased from 0.4843 to 0.0448; cosine neighbors printed | PASS |
| Notebook outputs | All 8 code cells have execution counts 1-8; no error outputs; three dendrogram images are embedded | PASS |
| Figure files | All three dendrogram PNGs exist in `figures/` | PASS |
| Optional pretrained Stanford GloVe | Missing-file path is handled without interrupting execution; the Stanford vector file is absent | NOT VERIFIED for actual pretrained loading; only the missing-file path is verified |

## Remaining limitations

- The phrase "knowledge corpus" is not tied to a named dataset in the professor checklist; Brown Corpus is the corpus selected for the full-corpus model implementations.
- Actual Stanford pretrained GloVe parsing and coverage are untested because the vector file is not present. The submission does not claim those vectors were loaded.
- The short-paragraph Word2Vec example is only a pipeline demonstration; it is too small for strong semantic conclusions.
- The 478-leaf original clustering plot is dense. The top-25 experiment is included as a readable companion, not as a replacement for the original exercise.
- Repository visibility and the required exact repository name remain unresolved; actual team names and IDs are also outstanding.
- No files were staged, committed, pushed, or changed on GitHub during this review.
