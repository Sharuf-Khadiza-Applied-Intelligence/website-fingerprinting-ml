# Dataset access and schema

The original analysis used a CSV called `control.csv`; one Colab section referred
to `control_data.csv`. The file is not supplied with this repository.

The original report describes 19,782 rows, 41 columns, approximately 1,000
website labels and no missing values. These claims have not been verified
against the CSV in the repository-preparation stage.

Before sharing this project publicly, confirm the original data source,
collection conditions, permission to use the data, and any restrictions on
redistribution. No dataset license or download link is assumed.

If you have authorized access, place the CSV at `data/control.csv` locally.
This directory's data files are ignored by Git. Do not commit raw traffic data,
packet sequences, credentials, or sensitive metadata.

Required target: `Website Number`. The three-feature baseline uses:
- `Average Packet Size (Abs Value)`
- `Average Negative Packet Size`
- `Average Positive Packet Size`

The five original sequence columns are omitted by name. The reported constant
`Sample Size` column is also omitted in the refactored pipeline. All remaining
features must be numeric; do not add extra identifiers or unreviewed fields.
`Standard Deviation of Total` is needed for the size-versus-spread figure.
Missing predictors are imputed using training medians; missing labels are
rejected. A stratified holdout and three-fold training CV require sufficient
observations for each class.

## Access Restrictions

The dataset used in this study is not publicly available
and is therefore excluded from this repository. The source
code, experimental methodology, and reported evaluation
results are provided to document the research. Reproduction
of the original experimental results requires authorized
access to the dataset. No raw network traffic data or packet
sequences are distributed through this repository.
