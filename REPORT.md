# Website Fingerprinting Using Machine Learning
### A privacy analysis of network traffic patterns

**Collaborators:** Md Sharuf Hossain and Khadiza Tul Kobra

## 1. Overview and research objectives

Encryption can conceal communication contents while leaving observable network
traffic characteristics. Statistical summaries such as packet sizes, directions,
counts and runs may therefore contain information about website identity.
This study explores the extent to which conventional machine learning can
classify known websites from such summaries without examining packet contents.

The primary objectives are to compare Random Forest, KNN and SVM classifiers;
examine the impact of hyperparameter selection and dimensionality reduction;
and consider implications for privacy and unintended information disclosure.

The original exploratory study reports 19,782 traces representing approximately
1,000 websites. A tuned RBF SVM achieved the highest reported accuracy:
approximately 74.7% in a closed-world evaluation. A uniform random guess among
1,000 equally eligible labels would succeed approximately 0.1% of the time.
The historical results are retained here, but have not been independently
reproduced because the original dataset and execution outputs were not supplied.

![Reported historical model comparison](images/reported_model_comparison.png)

## 2. Background and motivation

Website fingerprinting seeks to infer the identity of visited websites from
observable network traffic. Prior work on website fingerprinting is cited in
the original report (Panchenko et al., NDSS 2016). The present analysis
examines whether traditional classifiers can distinguish websites using
statistical traffic features rather than packet contents or deep learning.

The broader question is whether restricting access to raw information is
sufficient to prevent unintended inference from auxiliary characteristics.
The reported experimental setting is limited to known classes and does not
demonstrate privacy leakage in any medical dataset or actual browsing session.

## 3. Dataset

The following characteristics are reported in the original project materials.

| Characteristic | Reported value |
|---|---|
| Trace count | 19,782 |
| Columns, including target | 41 |
| Website labels | Approximately 1,000 |
| Average traces per class | Approximately 20 |
| Numerical predictors after excluding 5 sequence columns | 35 |
| Missing values | None reported |
| Target | Website Number |

Predictors include packet-size means, quantiles, standard deviations, counts,
traffic volumes and lengths of successive positive or negative packets.
The five raw sequence columns were excluded from the relevant historical
experiments. The original report also notes a constant `Sample Size` column
with value 100 across traces, which cannot discriminate website classes.

The original dataset source, trace collection conditions and redistribution
permissions remain to be documented. No raw data are distributed here.

## 4. Exploratory analysis

### 4.1 Descriptive statistics

| Feature | Mean | Std. dev. | Min | Max |
|---|---:|---:|---:|---:|
| Average absolute packet size | 610 | 183 | 175 | 1,217 |
| Average negative packet size | -1,062 | 200 | -1,430 | -405 |
| Average positive packet size | 175 | 29 | 112 | 720 |
| Negative packet-size 10th percentile | -1,438 | 23 | -1,460 | -1,208 |
| Number of unique packets | 185 | 80 | 20 | 854 |
| Longest negative packet run | 46 | 45 | 3 | 654 |
| Longest positive packet run | 13 | 4 | 4 | 50 |

These descriptive statistics were transcribed from the original report.
Average negative packet sizes had an absolute magnitude about six times that
of positive packet sizes. This could be consistent with smaller outgoing
requests and larger incoming responses if negative represents incoming
traffic; the sign convention was not documented.

The negative packet-size 10th percentile showed relatively low variability,
whereas unique packet counts and longest negative runs varied considerably.
Variability alone does not establish predictive importance.

### 4.2 Distribution and feature scaling

The original exploratory plots reportedly showed skewed distributions, with
secondary peaks near 270 and -580 for average absolute and average negative
packet size, respectively. Standardization rescales the variables without
removing skewness or multimodality. This is especially useful for distance-based
classifiers.

### 4.3 Packet size and spread

The original report described a nonlinear relationship between average
absolute packet size and standard deviation, with higher spread around
intermediate packet sizes. A possible explanation is a mixture of small and
large packets in those traces. This is a hypothesis, not a tested causal
explanation.

The original figure files were not supplied. The EDA module generates new
descriptive statistics, distribution plots and a packet-size/spread scatter
plot from an authorized dataset.

## 5. Historical methodology

Most original models used a single 80:20 train-test split. The three-feature
Random Forest instead used a 60:20:20 training-validation-test split.
The main comparisons used random seed 42; the separate KNN/PCA experiments
used seed 0. The splits were not stratified.

KNN and SVM used standardized numerical features. The exploratory PCA
experiment fitted PCA on the standardized training observations and transformed
the test set. Grid search in the original executable code used three-fold
cross-validation (despite a final comment mentioning five).

| Model | Evaluated hyperparameters in main grid search |
|---|---|
| KNN | Neighbors: 5, 7; uniform weights |
| Random Forest | Estimators: 50, 100; max depth: 5, 10 |
| SVM | RBF kernel; C: 1, 10 |

The search space was limited for computational reasons. The best configuration
within this grid is not necessarily globally optimal. Performance was reported
using accuracy, weighted precision, weighted recall and weighted F1.
Balanced accuracy was reported in selected experiments.

## 6. Original reported results

| Model configuration | Accuracy | Weighted precision | Weighted recall | Weighted F1 |
|---|---:|---:|---:|---:|
| **SVM tuned (RBF, C=10)** | **74.7%** | **0.782** | **0.747** | **0.743** |
| KNN with PCA, k=3, Manhattan* | 64.6% | 0.704 | 0.646 | 0.644 |
| KNN, k=3, Euclidean* | 64.5% | 0.700 | 0.645 | 0.643 |
| KNN selected by grid search, k=5 | 61.4% | 0.662 | 0.614 | 0.606 |
| SVM default (RBF, C=1) | 54.4% | 0.578 | 0.544 | 0.520 |
| Random Forest tuned (100 trees, depth 10) | 48.8% | 0.476 | 0.488 | 0.449 |
| Random Forest, three features | 20.4% | — | — | — |

*Different split from the main comparison. All values are rounded as reported,
not newly measured. The original report specifies 2,954 correct predictions
out of 3,957 for the tuned SVM (74.65%, or 74.7% to one decimal); the final
comment in the exploratory Python export instead says 74.6%. The underlying
run output is needed to adjudicate that discrepancy. The CSV accompanying
this report retains the report's rounded values.

### 6.1 Support Vector Machine

The tuned SVM improved reported accuracy from 54.4% to 74.7%, a difference of
20.3 percentage points, corresponding to an approximately 44.5% relative
reduction in classification error. The result is consistent with a model
benefiting from weaker regularization, although the data and exact run
conditions should be verified. Since C=10 was the highest tested value,
further tuning could be investigated, using training validation only.

### 6.2 K-Nearest Neighbors

The k=3 model reportedly achieved 64.5% accuracy versus 61.4% for the
k=5 model. Smaller neighborhoods may be helpful when each website has
relatively few examples. However, the random splits differed, so the
difference cannot be attributed solely to neighborhood size. The separate
k=3 experiment reported balanced accuracy of 65.1%, close to its reported
overall accuracy; this does not establish uniform performance across classes.

### 6.3 Principal Component Analysis

The original study reported reduction from 35 to 21 components (40% fewer
dimensions), while retaining at least 99% of variance. KNN accuracy was
comparable between the original (64.5%) and PCA (64.6%) configurations.
However, the distance metric changed from Euclidean to Manhattan as well,
confounding the independent effect of PCA. The two-dimensional projection
reportedly showed overlap; colors represented groups of website numbers
rather than individual classes. Explained variance alone does not establish
class-discriminative information.

### 6.4 Random Forest

The first baseline used three packet-size averages and achieved 20.4%
accuracy. The tuned Random Forest achieved 48.8% with a broader feature
representation. Since training size and model settings also differed,
the gain cannot be assigned exclusively to additional features. Maximum
tree depth was restricted to 5 or 10. Further controlled experiments would
be needed to determine whether deeper trees improve discrimination.

## 7. Discussion and implications for privacy

Across the reported experiments, classifiers substantially outperformed the
approximate uniform-guessing baseline. The findings suggest that observable
statistical features may retain substantial information about website
identity, even without access to packet contents. Model configuration
and feature representation appear important, but independent effects
require controlled comparisons.

The privacy lesson is that concealing original data does not necessarily
prevent inference from indirect information. This motivates research on
data representations that preserve analytical utility while reducing
unintended disclosure.

However, this is a closed-world classification study. Results cannot be
generalized to identifying real users' browsing activities, unknown
websites, changing pages, concurrent traffic, or medical records without
additional data and validation.

## 8. Limitations and excluded analyses

- Approximately 20 traces per site provide limited evidence for class-level
  performance. A single error can greatly change per-class accuracy.
- Original splits were non-stratified, and some differed between models.
- Single-split evaluations do not quantify split-to-split uncertainty.
- Potentially related traces and collection conditions were not documented.
- Hyperparameter grids were small.
- Raw sequence information was omitted; feature importance was not evaluated.
- The reported dataset provenance and permission to redistribute remain unknown.

Three original exploratory outputs are deliberately excluded:

1. A 26.1% Random Forest score was calculated over data containing training
   observations rather than a held-out set.
2. A multiclass ROC-AUC calculation (reported area 0.56) truncated mismatched
   class lists instead of aligning predicted probability columns with labels.
3. A website prediction-frequency analysis refitted an untuned,
   unscaled SVM rather than using the grid search's fitted best estimator.

These outputs do not constitute reliable generalization estimates.
Confidence margins based on assumed independent test observations are
also omitted because they do not reflect split variability or possible
dependence between traces.

## 9. Corrected repository protocol (prepared after the original study)

The refactored modules provide a consistent framework for a future rerun:

- Explicit dataset path and schema checks; drop the target, raw sequence
  columns and the reported constant Sample Size predictor.
- One stratified 80:20 holdout for every model, including the three-feature RF.
- Train-only median imputation, scaling and PCA, inside pipelines; CV fits
  these transformations independently in each fold.
- Three-fold stratified CV for the original limited KNN, RF and SVM grids.
- Matched Euclidean and Manhattan KNN comparisons, with and without PCA,
  to help isolate the independent effects.
- Seeded RF and split; store accuracy, weighted metrics, balanced accuracy,
  number correct, search results, and run metadata.
- Select the best tuned family using training CV, not holdout rankings.

These are changes to the experimental protocol, not evidence of newly improved
performance. In particular, excluding Sample Size, using stratified splits
and giving the three-feature baseline the same training size as other models
can produce different scores. The original notebook's dataset-state ambiguity
also means exact reproduction cannot be guaranteed.

The supplied historical results are stored separately in
[results/reported_model_performance.csv](results/reported_model_performance.csv).
Fresh calculations are written to the ignored outputs directory by the runner.

## 10. Future work

Future work should establish reproducibility using the original authorized
dataset, document trace collection conditions, use repeated stratified or
group-aware evaluation where grouping metadata exist, and measure variation
across splits. Additional controlled studies could evaluate deeper RF models,
broader SVM and KNN grids, and feature ablation or permutation importance.
Open-world evaluation and defenses that reduce unwanted metadata disclosure
would help characterize more realistic privacy risks. These experiments have
not been completed as part of this repository preparation.

## 11. Conclusion

This study investigates the information retained in network traffic summary
statistics. A tuned SVM reached approximately 74.7% reported accuracy among
approximately 1,000 known websites, while KNN and PCA provided useful
comparative insights. The results point toward a broader privacy concern:
information can remain inferable from observable metadata even when
underlying contents are inaccessible. Reproduction on the original dataset
and evaluation under controlled, realistic conditions remain essential.

## 12. Reproduction and attribution

See [README.md](README.md) and [data/README.md](data/README.md) for the modular
pipeline and dataset requirements. No original notebook file, authorized CSV,
or original generated figures were supplied for repository preparation.

The original research was a collaborative project. See
[CONTRIBUTORS.md](CONTRIBUTORS.md) for the repository-preparation split and
attribution requirements.

### Reference from the original report

Panchenko, A., et al. (2016). *Website Fingerprinting at Internet Scale*.
Network and Distributed System Security Symposium (NDSS).
https://www.comsys.rwth-aachen.de/fileadmin/papers/2016/2016-panchenko-ndss-fingerprinting.pdf

## Data Availability

The dataset used in this study is not publicly available
and is therefore excluded from this repository. The source
code, experimental methodology, and reported evaluation
results are provided to document the research. Reproduction
of the original experimental results requires authorized
access to the dataset. No raw network traffic data or packet
sequences are distributed through this repository.
