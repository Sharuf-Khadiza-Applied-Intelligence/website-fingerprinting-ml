# Website Fingerprinting Using Machine Learning
### A privacy analysis of network traffic patterns

**Collaborators:** Md Sharuf Hossain and Khadiza Tul Kobra

## Overview

Can statistical network traffic features reveal a website's identity without
accessing packet contents? This exploratory project compares Random Forest,
k-nearest neighbors (KNN), and support vector machine (SVM) classifiers using
a reported dataset of 19,782 traffic traces from approximately 1,000 websites.

The original report's best-performing configuration was an RBF SVM
with `C=10`, reaching approximately **74.7% reported held-out accuracy**,
compared with an approximate 0.1% uniform random-guessing baseline.
These historical results have not been independently reproduced.

![Reported model comparison](images/reported_model_comparison.png)

## Findings

- Tuning the SVM's regularization parameter was associated with higher
  reported accuracy than the default configuration.
- PCA retained 99% of variance with a reported 21 of 35 dimensions;
  KNN performance was similar, but the distance metric also changed.
- Random Forest using three packet-size averages had limited predictive
  performance compared with the broader feature representation.
- Results are closed-world: they do not establish real-world tracking
  performance or vulnerability of any specific person or medical dataset.

## Repository layout

| Path | Contents |
|---|---|
| [REPORT.md](REPORT.md) | Full report, experimental limitations, and future work |
| [CONTRIBUTORS.md](CONTRIBUTORS.md) | Collaboration and repository-preparation roles |
| [data/README.md](data/README.md) | Dataset access and schema |
| [src/](src/) | Modular analysis and model pipelines |
| [results/](results/) | Original reported results (not reproduced) |
| [images/](images/) | Historical result visualization and figure notes |
| [tests/](tests/) | Tests using synthetic data only |

## Reproduce using an authorized dataset

Python 3.10+ is recommended. From the repository root:

```bash
python -m venv .venv
```

Activate the environment (Windows PowerShell:
`.\.venv\Scripts\Activate.ps1`; macOS/Linux:
`source .venv/bin/activate`). Then:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m src.model_comparison --data data/control.csv
```

The original CSV is not included. See the [dataset instructions](data/README.md).
The corrected pipeline uses a single stratified 80:20 split, train-only
transformations, three-fold stratified training CV, and deterministic seeds.
It writes fresh results, figures and metadata to ignored `outputs/`.
The pipeline may require substantial time on the original dataset.

The new protocol is **not an exact reproduction** of the exploratory notebook.
Do not expect identical scores. Tests verify implementation behavior, not the
original research claims.

## Research context

The study illustrates how observable statistical metadata may expose
information even when content is hidden. This is relevant to data privacy
and inference risk more broadly, including privacy-sensitive AI applications.

Original background reference: Panchenko et al., *Website Fingerprinting
at Internet Scale*, NDSS 2016 (as cited in the original report).

## Attribution and data rights

Both named collaborators worked on the project. The repository-preparation
division is documented separately from the original research contributions.
The original export identifies a group project: confirm all contributors
and any publication permissions before making this repository public.
No code or dataset license is assumed.

## Data Availability

The dataset used in this study is not publicly available
and is therefore excluded from this repository. The source
code, experimental methodology, and reported evaluation
results are provided to document the research. Reproduction
of the original experimental results requires authorized
access to the dataset. No raw network traffic data or packet
sequences are distributed through this repository.

## Original Exploratory Analysis

The complete original Python analysis is preserved in
[original_analysis/](original_analysis/).

The archive documents the original exploratory experiments,
while the modular implementation in `src/` provides a
more consistent evaluation framework. See the archival
documentation for methodological limitations and dataset
access restrictions.
