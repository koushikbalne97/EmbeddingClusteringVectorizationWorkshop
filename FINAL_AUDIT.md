# Lab 3 Final Review and Assignment Audit

## Sources and submission context

The uploaded professor-provided notebook `EmbeddingClusteringVectorizationWorkshop_Fall2025(1).ipynb`, including its final workshop instructions and submission checklist, is the authoritative source for professor requirements. The Fall 2025 reference notebook has pre-existing workspace modifications; it was not modified during this review.

The professor approved this as an individual submission, as confirmed by the student. The source notebook contains a default teams-of-two instruction; the professor-approved individual arrangement resolves that requirement for this submission.

The professor uses the phrase "knowledge corpus" but does not name a specific dataset. The submission selects the NLTK Brown Corpus for full-corpus Word2Vec and locally trained count-based GloVe.

## A. Professor-required workshop and submission components

| Professor requirement | Location in submission | Verification evidence | Status |
|---|---|---|---|
| Document collection | Notebook cell 4 (`sample_text`) and cell 2 (Brown sentence collection) | Sample paragraph is used as a document; Brown Corpus is loaded for full-corpus experiments | PASS |
| Tokenizer | Notebook cell 4 | `re.findall(r"[a-z]+", sample_text.lower())` tokenizes the paragraph into lowercase alphabetic tokens | PASS |
| Normalization pipeline | Notebook cells 1, 2, and 4 | Code lowercases text; documentation explains alpha filtering and punctuation choices, including the original clustering exception | PASS |
| Predictive Word2Vec model using the knowledge corpus | Notebook section 2, cell 4 | Full-Brown CBOW and Skip-gram outputs show 100-dimensional vectors and cosine-ranked neighbors; short paragraph demo is retained | PASS |
| Count-based GloVe model using the knowledge corpus | Notebook section 4, cell 13 | Brown co-occurrence counts train target/context vectors and biases; saved run produced 400 x 50 vectors and weighted loss fell from 0.4843 to 0.0448 | PASS |
| Markdown explanations for major steps | Notebook sections 1-6 | Explains preprocessing, CBOW/Skip-gram objectives, co-occurrences and windows, clustering scope/complexity, Ward versus Brown clustering, GloVe objective, pretrained distinction, and limitations | PASS |
| Word2Vec versus GloVe comparison table | Notebook section 6 | Table compares training signal, Brown data, learned vectors, similarity outputs, and interpretation limits | PASS |
| README dataset description | `README.md`, Dataset section | Describes the Brown Corpus and its multi-genre American English texts | PASS |
| README dataset link and license information | `README.md`, Dataset section | Links to NLTK corpus docs/package and package license metadata; describes the listed non-commercial terms | PASS |
| Team identification | Professor workshop directions; README submission-format section | Professor approved individual submission; team-member placeholders are not applicable | NOT APPLICABLE – Individual Submission Approved by Professor |
| Required GitHub repository name | Required name: `EmbeddingClusteringVectorizationWorkshop`; configured `origin` remote | Remote URL is `https://github.com/koushikbalne97/EmbeddingClusteringVectorizationWorkshop.git`, matching the required name | PASS |
| Public GitHub repository | Professor checklist requires a public repository | Remote is configured, but public visibility was not independently verified | NOT VERIFIED |
| Submission notebook and README present | Project root | `EmbeddingClusteringVectorizationWorkshop.ipynb` and `README.md` are present | PASS |

### Student information and GitHub actions still required

- The current remote is `https://github.com/koushikbalne97/EmbeddingClusteringVectorizationWorkshop.git`, matching the required repository name. Public visibility has not been independently verified. Verify visibility before submission. No remote changes are recommended by this audit.

## B. Additional work in the submission

These experiments are useful additions and are not presented as separate mandatory professor checklist items.

- **Original clustering reproduction:** first 50 Brown sentences, lowercase every token including punctuation, sorted all-unique vocabulary; 478 tokens and a 478 x 478 matrix; window 2; Ward/Euclidean linkage.
- **Top-25 clustering experiment:** first 50 sentences, top 25 frequent alphabetic words with alphabetical tie-breaking; 25 x 25 matrix.
- **Expanded clustering experiment:** full usable Brown Corpus, top 40 words; 40 x 40 matrix.
- **Dendrograms:** `figures/brown_corpus_dendrogram.png`, `figures/brown_corpus_first50_top25_dendrogram.png`, and `figures/brown_corpus_full_top40_dendrogram.png`.
- **Short-paragraph Word2Vec demonstration:** CBOW and Skip-gram on the original example paragraph.
- **Additional full-Brown Word2Vec experiment:** separate CBOW and Skip-gram models trained on Brown Corpus.
- **Validation and reproducibility:** sorted vocabularies, matrix shape/symmetry and window-boundary checks, direct reference-loop comparison for the original clustering matrix, Ward linkage dimensions/labels, fixed seeds where practical, and saved notebook outputs.

## Technical and workspace review

| Check | Evidence | Status |
|---|---|---|
| Notebook structure and IDs | 19 cells; all have unique IDs | PASS |
| Notebook code execution | 8 code cells have execution counts 1-8; saved outputs contain no errors | PASS |
| Embedded figures and artifacts | Three PNG images are embedded and the corresponding files exist; Skip-gram model exists | PASS |
| CBOW and Skip-gram | Saved outputs show both sample and full-Brown models produce vectors and similar-word results | PASS |
| Count-based GloVe | Saved outputs show `(400, 50)` vectors, decreasing objective loss, and neighbors | PASS |
| Optional pretrained GloVe | Missing-file path reports a relative path and continues | PASS for missing-file handling only; actual pretrained vector loading is NOT VERIFIED |
| Dependencies | `requirements.txt` packages match the installed Python 3.12.10 `.venv`; required libraries are present | PASS |
| Portable paths | Optional pretrained-file lookup is rooted at `PROJECT_DIR`; saved missing-file output uses a relative path | PASS |
| Figures | Three experiment figures are saved under project-relative `figures/` | PASS |
| AI/tool artifact search | No ChatGPT/OpenAI/GPT/Copilot/Codex or internal conversation text was found in submission/docs; the sample's Artificial Intelligence reference is legitimate course content | PASS |
| Git safety | Branch is `main`; configured remote name matches required name; no files staged/committed/pushed in this review | PASS |

The README setup instructions use the project's Python 3.12.10 environment and `requirements.txt`. A new clean environment installation was not performed. Saved notebook outputs show no Matplotlib warnings. The Stanford vector file is absent, so pretrained vector parsing and coverage remain untested.

## Individual-submission approval

The student confirmed that the professor approved an individual submission. Team identification is therefore marked not applicable for this approved submission.

## AI-related content and attribution

The professor's final checklist does not include an AI-use disclosure requirement. No tool-related or internal conversation text appears as content in the submitted notebook or README. The search terms ChatGPT, OpenAI, GPT, Copilot, and Codex are mentioned here only to document the review scope. The sample's Artificial Intelligence reference is legitimate technical content. No authorship claim has been added. Dataset source and license links are documented in `README.md`.

## Remaining limitations

- Public visibility of the correctly named GitHub repository remains unverified.
- The specific intended "knowledge corpus" is not named in the professor checklist; Brown Corpus is the selected corpus for the full-corpus model work.
- Actual pretrained Stanford GloVe loading is untested because the file is absent.
- The short paragraph is a pipeline demonstration, not enough data for strong semantic claims; compact Brown/GloVe runs are educational demonstrations.
- The original 478-token dendrogram is dense; the top-25 view is a readable additional experiment.

No notebook implementation, original reference notebook, Git remote, branch, or Git history was changed for this individual-submission documentation review. No files were staged, committed, or pushed.
