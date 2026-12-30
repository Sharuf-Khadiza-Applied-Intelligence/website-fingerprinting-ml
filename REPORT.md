# Website Fingerprinting Using Machine Learning: A Privacy Analysis of Network Traffic Patterns

**Collaborators: Md Sharuf Hossain and Khadiza Tul Kobra**

## 1. Project Overview

Encryption protects the contents of network communications, but observable traffic characteristics, such as packet sizes, directions, and transmission patterns, may still reveal sensitive information about user activity.

This project investigates whether machine learning models can identify websites using statistical features extracted from network traffic without accessing packet contents.

The analysis evaluates Random Forest, k-Nearest Neighbors (KNN), and Support Vector Machine (SVM) classifiers using 19,782 network traffic traces representing approximately 1,000 websites. It examines the effectiveness of statistical feature representations, dimensionality reduction, and hyperparameter optimization in website identification.

Key result: A tuned SVM achieved a reported classification accuracy of approximately 74.7% in a closed-world evaluation setting, compared with an approximate uniform random-guessing baseline of 0.1%.

## 2. Research Objectives

The primary objective is to investigate the extent to which observable network traffic characteristics can disclose website identity without access to packet contents.

Specifically, this study addresses the following research questions:

- How accurately can traditional machine learning models identify websites from packet-size statistics?
- How does hyperparameter optimization influence classification performance?
- Can dimensionality reduction preserve useful information while reducing feature-space complexity?
- To what extent do simple packet-size averages distinguish websites?
- What privacy implications arise from the ability to infer website identity from network traffic metadata?

## 3. Background and Motivation

Website fingerprinting is a traffic analysis technique that attempts to identify websites visited by users based on observable communication patterns.

Although encryption conceals packet contents, characteristics such as packet size, direction, frequency, and traffic volume may remain observable. These characteristics can potentially serve as indirect indicators of browsing activity.

Previous research has demonstrated that encrypted network traffic can contain identifiable patterns that enable website classification under certain experimental conditions.

This project investigates whether conventional machine learning algorithms, without relying on deep learning architectures or packet-content inspection, can extract meaningful website-specific information from statistical traffic representations.

The broader motivation is to understand the limitations of content-level privacy protection and the potential disclosure of sensitive information through auxiliary data.

## 4. Dataset Description

The original study reports 19,782 network traffic traces and 41 columns, including the target variable. The dataset is not publicly available and is excluded from this repository.

| Dataset characteristic | Description |
| --- | --- |
| Total observations | 19,782 |
| Original columns | 41 |
| Website classes | Approximately 1,000 |
| Average observations per class | Approximately 20 |
| Numerical input features | 35 |
| Missing values | None reported in the initial dataset |
| Target variable | Website Number |
| Problem type | Multiclass classification |

Five columns containing raw packet sequences were excluded from the primary classification experiments. The remaining numerical features represent statistical characteristics of network traffic.

### Feature Categories

| Category | Representative features |
| --- | --- |
| Packet-size statistics | Mean, minimum, maximum, and standard deviation |
| Directional statistics | Average positive and negative packet sizes |
| Distribution statistics | 10th, 25th, 50th, 75th, and 90th percentiles |
| Traffic volume | Total positive, negative, and absolute packet sizes |
| Packet frequency | Total packet counts and unique packet counts |
| Sequential characteristics | Longest positive and negative packet runs |

The dataset also contains a constant Sample Size feature with a value of 100 across all observations. Because this feature does not vary between samples, it provides no discriminatory information.

## 5. Exploratory Data Analysis

Exploratory data analysis was conducted to examine feature distributions, variability, directional traffic characteristics, and relationships between statistical features.

### 5.1 Descriptive Statistics

| Feature | Mean | Standard deviation | Minimum | Maximum |
| --- | --- | --- | --- | --- |
| Average absolute packet size | 610 | 183 | 175 | 1,217 |
| Average negative packet size | −1,062 | 200 | −1,430 | −405 |
| Average positive packet size | 175 | 29 | 112 | 720 |
| Negative packet-size 10th percentile | −1,438 | 23 | −1,460 | −1,208 |
| Number of unique packets | 185 | 80 | 20 | 854 |
| Longest negative packet run | 46 | 45 | 3 | 654 |
| Longest positive packet run | 13 | 4 | 4 | 50 |

The descriptive statistics reveal substantial differences between positive and negative packet sizes. The absolute magnitude of the average negative packet size is approximately six times larger than that of positive packets.

If negative values represent incoming traffic, this pattern would be consistent with typical web browsing behavior, where relatively small requests are followed by larger responses. However, the direction convention is not explicitly documented in the available dataset description.

Features also exhibit different levels of variability. For example, the negative packet-size 10th percentile is relatively stable, whereas the number of unique packets and longest negative packet run vary considerably.

These differences motivate further investigation into their potential discriminatory value, although variability alone does not establish predictive importance.

### 5.2 Feature Distributions and Standardization

Several packet-size features exhibit skewed or potentially multimodal distributions, suggesting heterogeneous traffic characteristics across observations.

Standardization transforms features to comparable numerical scales while preserving their underlying distributional shapes. This preprocessing step is particularly important for distance-based algorithms such as KNN and SVM, where differences in feature magnitude can disproportionately influence model behavior.

![Four feature distributions before and after standardization](images/original_feature_distributions.png)

*Figure 1. Original notebook output showing four training-feature distributions before scaling (top) and after scaling (bottom). Standardization changes their scale, while the skewness and secondary peaks remain visible.*

### 5.3 Relationship Between Packet Size and Variability

The relationship between average absolute packet size and overall packet-size standard deviation exhibits a nonlinear pattern.

Observations with intermediate average packet sizes tend to exhibit greater variability, while observations near the lower and upper extremes generally exhibit smaller variability.

One possible explanation is that intermediate averages result from a mixture of smaller and larger packets, whereas extreme averages reflect more homogeneous packet-size distributions.

This observation suggests that nonlinear models may be useful for capturing relationships within network traffic data.

![Average packet size versus overall standard deviation](images/original_size_vs_spread.png)

*Figure 2. Original descriptive scatter plot of average absolute packet size and overall standard deviation. The relationship is nonlinear; several observations lie above the main pattern. The plot is descriptive and does not establish causality.*

## 6. Experimental Methodology

### 6.1 Data Preprocessing

The primary preprocessing workflow consisted of:

1. Loading and inspecting the dataset.
2. Examining missing values and feature distributions.
3. Excluding raw packet-sequence columns from the primary experiments.
4. Separating numerical features from the website identifier.
5. Dividing observations into training and testing subsets.
6. Standardizing numerical features where appropriate.
7. Applying Principal Component Analysis in a separate dimensionality-reduction experiment.

Standardization and PCA were fitted on training data and subsequently applied to the corresponding test data in the KNN dimensionality-reduction experiments.

### 6.2 Experimental Design

Most classification experiments used an 80:20 training-test split, producing approximately 3,957 test observations.

The initial three-feature Random Forest experiment used a 60:20:20 training-validation-test split.

The main comparative experiments used three-fold cross-validation with grid search for hyperparameter selection.

Some preliminary experiments used different random seeds and data splits. Consequently, comparisons across all experimental configurations should be interpreted as exploratory rather than fully controlled. The original executable code uses three-fold cross-validation (a final code comment instead mentions five).

### 6.3 Machine Learning Models

Three traditional machine learning algorithms were evaluated.

| Model | Motivation |
| --- | --- |
| Random Forest | Captures nonlinear feature interactions through an ensemble of decision trees. |
| k-Nearest Neighbors | Evaluates whether traffic traces from the same website occupy similar regions of feature space. |
| Support Vector Machine | Uses nonlinear decision boundaries to distinguish websites with overlapping traffic characteristics. |

### 6.4 Hyperparameter Optimization

Grid search was applied to evaluate a limited set of model configurations.

| Model | Hyperparameter | Search space |
| --- | --- | --- |
| KNN | Number of neighbors | 5, 7 |
| KNN | Weights | Uniform |
| Random Forest | Number of trees | 50, 100 |
| Random Forest | Maximum tree depth | 5, 10 |
| SVM | Regularization parameter, C | 1, 10 |
| SVM | Kernel | RBF |

The search space was intentionally restricted to reduce computational requirements. Therefore, the selected configurations represent the best-performing settings within the evaluated search space rather than globally optimal configurations.

### 6.5 Evaluation Metrics

Model performance was evaluated using:

- Classification accuracy
- Weighted precision
- Weighted recall
- Weighted F1-score
- Balanced accuracy in selected experiments

Weighted metrics account for the number of test observations associated with each website class. Balanced accuracy provides complementary information by assigning equal importance to each represented class.

## 7. Experimental Results

### 7.1 Overall Model Performance

| Model configuration | Accuracy | Weighted precision | Weighted recall | Weighted F1 |
| --- | --- | --- | --- | --- |
| **Tuned SVM (RBF, C=10)** | **74.7%** | **0.782** | **0.747** | **0.743** |
| KNN with PCA, k=3\* | 64.6% | 0.704 | 0.646 | 0.644 |
| KNN, k=3\* | 64.5% | 0.700 | 0.645 | 0.643 |
| KNN, k=5 | 61.4% | 0.662 | 0.614 | 0.606 |
| Default SVM (RBF, C=1) | 54.4% | 0.578 | 0.544 | 0.520 |
| Tuned Random Forest | 48.8% | 0.476 | 0.488 | 0.449 |
| Three-feature Random Forest | 20.4% | — | — | — |
| Uniform random-guessing baseline | ≈0.1% | — | — | — |

\* The KNN experiments with k=3 used a different random split from the main comparative experiments.

The tuned SVM achieved the highest reported accuracy, precision, recall, and F1-score among the evaluated configurations.

Given the approximately 1,000 website classes, these findings suggest that statistical network traffic representations contain substantial information associated with website identity.

The reported numerical results are derived from the original exploratory analysis and have not yet been independently reproduced on the restricted dataset. The supplied original notebook's saved grid-search output confirms an accuracy of 0.7465 (74.65%), weighted precision of 0.7823, weighted recall of 0.7465, and weighted F1 of 0.7430 for the tuned SVM. The original written report specifies 2,954 correct predictions out of 3,957, consistent with the saved rounded accuracy and approximately 74.7% to one decimal place; the final exploratory code comment states 74.6%. The table follows the written report's rounding. Verification of saved outputs is not independent reproduction.

![Original notebook bar chart comparing the three tuned model families](images/original_model_comparison.png)

*Figure 3. Original notebook's saved model-comparison chart, with tuned KNN (0.6141), Random Forest (0.4880), and SVM (0.7465). These are historical held-out results, not a fresh run.*

![Historical model accuracy comparison (reported results, not independently reproduced)](images/reported_model_comparison.png)

*Figure 4. Expanded historical model comparison visualized from the reported values; the underlying model configurations and splits differ. The figure is not evidence of a new run.*

### 7.2 Support Vector Machine

SVM demonstrated the largest observed improvement following hyperparameter optimization.

| Configuration | Accuracy |
| --- | --- |
| Default SVM, C=1 | 54.4% |
| Tuned SVM, C=10 | 74.7% |
| Absolute improvement | 20.3 percentage points |
| Relative reduction in classification error | Approximately 44.5% |

Increasing the SVM parameter C from 1 to 10 (corresponding to weaker regularization) substantially improved reported classification performance.

This suggests that the stronger regularization associated with the default configuration may have limited its ability to capture complex decision boundaries across a large number of website classes.

However, because C=10 was the largest value included in the search, further experiments are required to determine whether additional improvements are possible.

Joint optimization of C and the RBF kernel parameter gamma represents a natural extension of this experiment.

### 7.3 k-Nearest Neighbors

KNN demonstrated competitive performance despite its relatively simple classification mechanism.

The k=3 configuration achieved approximately 64.5% accuracy, compared with 61.4% for the k=5 configuration.

One possible explanation is that smaller neighborhoods are better suited to datasets containing relatively few training observations per class. Larger neighborhoods may incorporate observations belonging to other websites with similar traffic characteristics.

However, the configurations were evaluated using different random splits. A controlled comparison is therefore necessary before attributing the performance difference exclusively to the number of neighbors.

### 7.4 Principal Component Analysis

PCA was applied to standardized features to investigate whether a lower-dimensional representation could preserve useful classification information.

| Property | Original representation | PCA representation |
| --- | --- | --- |
| Number of dimensions | 35 | 21 |
| Retained variance | 100% | At least 99% |
| Dimensionality reduction | — | 40% |
| Reported KNN accuracy | 64.5% | 64.6% |

The PCA transformation retained at least 99% of the original variance while reducing the feature space from 35 dimensions to 21.

The comparable classification performance suggests that substantial dimensionality reduction may be possible without materially reducing predictive accuracy under the evaluated configurations.

However, the distance metric also changed from Euclidean to Manhattan distance. Consequently, the independent contribution of PCA cannot be isolated from this experiment.

The original report describes considerable overlap in the two-dimensional PCA visualization. Colors represent ranges of website labels, not individual websites, so visual overlap alone cannot establish class separability. Higher-dimensional representations may be useful for capturing the discriminatory information present in network traffic.

![Training observations before PCA, first two standardized features](images/original_before_pca.png)

*Figure 5. Original notebook's training observations plotted using the first two standardized features (absolute and negative average packet size). Colors represent ranges of website IDs rather than 1,000 distinct class colors.*

![Training observations after PCA](images/original_scaled_pca.png)

*Figure 6. Original two-component PCA of standardized training features. The substantial overlap illustrates the limitations of a two-dimensional visualization. This visualization is distinct from the 21-component classification experiment.*

![Exploratory PCA view using unscaled training features](images/original_unscaled_pca.png)

*Figure 7. Additional original PCA plot from a later comparison cell using the unscaled training matrix. Because scaling and feature magnitudes affect PCA, this projection should not be treated as directly equivalent to Figure 6.*

### 7.5 Random Forest

The initial Random Forest experiment used only three features:

- Average absolute packet size
- Average negative packet size
- Average positive packet size

This configuration achieved approximately 20.4% classification accuracy.

The expanded Random Forest experiment achieved approximately 48.8% accuracy using a broader feature representation and hyperparameter optimization.

Although this improvement suggests that additional statistical characteristics may provide useful information, the experiments also differed in training-set size and model configuration. The improvement cannot therefore be attributed exclusively to feature expansion.

The maximum tree depth evaluated during grid search was 10. This relatively restrictive search space may have limited the model's ability to distinguish approximately 1,000 classes.

Further experiments with deeper trees and alternative ensemble configurations are required before drawing broader conclusions about the suitability of tree-based models.

## 8. Key Findings and Discussion

### 8.1 Statistical Traffic Features Contain Discriminatory Information

The reported performance of the evaluated classifiers suggests that packet-size statistics and directional traffic characteristics contain meaningful information about website identity.

The best-performing model substantially exceeded the approximate uniform random-guessing baseline without accessing packet contents.

This highlights the potential for indirect information disclosure through observable network metadata.

### 8.2 Hyperparameter Selection Is Critical

The improvement in SVM performance demonstrates the importance of model configuration when addressing high-dimensional multiclass classification problems.

Evaluating algorithms exclusively under default settings may lead to misleading conclusions about their relative effectiveness.

### 8.3 Feature Representations Exhibit Redundancy

The ability of PCA to retain at least 99% of feature variance using only 21 components suggests substantial redundancy within the original statistical representation.

This is consistent with the presence of multiple features derived from related packet-size distributions, counts, and traffic totals.

However, variance preservation does not necessarily guarantee preservation of class-discriminative information.

### 8.4 Simple Statistical Features Are Insufficient on Their Own

The three-feature Random Forest experiment demonstrates that average packet sizes alone provide limited website discrimination under the evaluated configuration.

More comprehensive statistical representations appear promising for capturing the complexity of website-specific traffic patterns.

### 8.5 Aggregate Performance Does Not Fully Describe Class-Level Behavior

The k=3 KNN experiment reported a balanced accuracy of approximately 65.1%, compared with an overall accuracy of approximately 64.5%.

The similarity between these metrics suggests that differences in class frequency may have had a limited effect on aggregate performance in that experiment.

Nevertheless, the relatively small number of test observations per website prevents reliable conclusions about individual class performance.

## 9. Privacy and Security Implications

The findings illustrate an important distinction between protecting data contents and protecting information that can be inferred from observable characteristics.

Even when direct access to sensitive information is restricted, auxiliary data may retain patterns that enable machine learning models to infer information about underlying activities.

In the context of network security, packet sizes and directional traffic statistics may reveal browsing behavior without exposing packet contents.

This principle has broader relevance to privacy-sensitive machine learning applications, where removing direct identifiers or restricting access to raw data does not necessarily eliminate the possibility of indirect information disclosure.

The results motivate further investigation into privacy-preserving data representations and the balance between information utility and unintended disclosure.

Importantly, the reported accuracy applies only to the evaluated closed-world dataset. It does not establish that real-world browsing activity can be identified with the same level of accuracy.

## 10. Experimental Limitations

Several limitations should be considered when interpreting the findings.

| Limitation | Potential impact |
| --- | --- |
| Limited observations per website | Reduces the reliability of class-specific performance estimates. |
| Non-stratified data splits | May produce uneven class representation in training and testing subsets. |
| Different random splits | Limits direct comparability between selected experiments. |
| Restricted hyperparameter search | May underestimate the achievable performance of individual algorithms. |
| Single-split evaluation | Does not capture performance variability across independent splits. |
| Closed-world classification | Does not evaluate the ability to recognize previously unseen websites. |
| Exclusion of raw packet sequences | May discard useful sequential information. |
| Dataset provenance | Collection conditions and temporal characteristics require further documentation. |
| Feature importance not evaluated | Limits conclusions about which traffic characteristics contribute most strongly to predictions. |

### Excluded Exploratory Results

Three preliminary outputs were excluded from the reported model comparison because of methodological concerns:

- A Random Forest accuracy of approximately 26.1% was calculated using observations that included training data.
- A preliminary multiclass ROC-AUC calculation used inconsistent class alignment between target labels and predicted probabilities.
- A subsequent SVM prediction-frequency analysis refitted the classifier without retaining the optimized preprocessing and hyperparameter configuration.

These outputs are not considered reliable evidence of generalization performance.

## 11. Future Research Directions

Future work will focus on improving experimental reliability, understanding the sources of discriminatory information, and evaluating privacy implications under more realistic conditions.

### 11.1 Reproducible Experimental Framework

- Establish a consistent preprocessing pipeline.
- Use identical stratified data splits across models.
- Set random seeds for all stochastic algorithms.
- Report repeated cross-validation results with measures of variability.

### 11.2 Extended Model Optimization

- Jointly optimize SVM regularization and kernel parameters.
- Evaluate a broader range of KNN neighborhood sizes.
- Investigate deeper Random Forest configurations.
- Compare additional machine learning architectures.

### 11.3 Feature-Level Interpretation

- Evaluate permutation-based feature importance.
- Investigate correlations and redundancy among statistical features.
- Conduct controlled feature-ablation experiments.
- Compare directional, distributional, and sequential feature representations.

### 11.4 Expanded Performance Evaluation

- Evaluate top-5 and top-10 classification accuracy.
- Investigate class-level confusion patterns.
- Compare dimensionality-reduction methods under identical experimental conditions.
- Assess performance variability across repeated experiments.

### 11.5 Sequential Traffic Modeling

Investigate whether raw packet sequences provide additional discriminatory information using architectures capable of learning sequential representations, such as one-dimensional convolutional neural networks and attention-based models.

### 11.6 Open-World Evaluation and Privacy Protection

Extend the experimental framework to include previously unseen websites, temporal traffic variations, and more realistic browsing conditions.

Future experiments could also investigate how privacy-preserving traffic transformations affect the relationship between classification performance and unintended information disclosure.

## 12. Conclusion

This project investigated website identification using traditional machine learning algorithms and statistical representations of network traffic.

Among the evaluated configurations, the tuned Support Vector Machine achieved the highest reported classification accuracy of approximately 74.7%. KNN demonstrated competitive performance, while PCA substantially reduced feature dimensionality with comparable reported classification accuracy under a modified model configuration.

The findings suggest that observable network traffic characteristics can retain substantial information about website identity, even when packet contents are not directly examined.

Beyond website classification, this study highlights a broader privacy challenge: restricting access to original data does not necessarily prevent sensitive information from being inferred through auxiliary characteristics.

Further research is necessary to establish reproducibility, evaluate performance under realistic open-world conditions, and investigate methods for reducing unintended information disclosure.

## 13. Reproducing the Analysis

The original exploratory analysis was developed using Google Colab and Python. The original experimental logic and plotting commands are preserved in [original_analysis/website_breadcrumbs_analysis.py](original_analysis/website_breadcrumbs_analysis.py), with notebook-location information and personal/group identifiers anonymized. See [archival notes](original_analysis/README.md) for its limitations.

A refactored implementation is provided in [src/](src/). It uses a common stratified 80:20 holdout, training-only median imputation, scaling and PCA, three-fold stratified training cross-validation, seeded Random Forest models, and matched KNN comparisons with and without PCA. The three-feature Random Forest uses the common holdout rather than the original 60:20:20 split. The reported constant Sample Size feature is omitted. These methodological changes are intended to improve comparability; they do not constitute an exact reproduction of the original study.

### Data Availability

The dataset used in this study is not publicly available and is therefore excluded from this repository. Source code, experimental methodology, and reported evaluation results are provided to document the research, subject to applicable publication permissions. Reproduction of the original experimental results requires authorized access to the dataset. No raw network traffic data or packet sequences are distributed through this repository. The dataset provenance and collection conditions require further documentation; see [dataset instructions](data/README.md).

### Dependencies and execution

From the repository root, create and activate a Python virtual environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The four unit tests, including a nine-configuration model-suite test, use synthetic data. Passing these tests verifies implementation behavior, not the original numerical findings.

If authorized access to the dataset is available, place the CSV at `data/control.csv` locally and run:

```bash
python -m src.model_comparison --data data/control.csv
```

The runner generates fresh results, figures, and metadata in `outputs/`, which is ignored by Git. Historical results remain separately available in [results/reported_model_performance.csv](results/reported_model_performance.csv).

### Figures

The original notebook was subsequently supplied with saved outputs. Six original plots have been retrieved directly without rerunning the analysis; the two unreliable preliminary evaluation plots were excluded. The historical comparison chart previously generated from the report remains labeled separately. A disclosure-reviewed [original Jupyter notebook](original_analysis/Website_fingerprint_Analysis.ipynb) preserves the original code, selected aggregate outputs, and six figures while omitting raw record displays, class-level confusion counts, individual predictions, private metadata, and unreliable preliminary results. Scatter plots depict individual observations and all retained outputs require confirmation of permission to publish. No dataset has been distributed or independently analyzed during repository preparation.

## 14. References

1. Panchenko, A., et al. (2016). Website Fingerprinting at Internet Scale. Network and Distributed System Security Symposium (NDSS).
   https://www.comsys.rwth-aachen.de/fileadmin/papers/2016/2016-panchenko-ndss-fingerprinting.pdf
2. Scikit-learn documentation.
   https://scikit-learn.org/stable/

## 15. Contributors and Acknowledgments

This project was originally developed as a collaborative machine learning analysis. Md Sharuf Hossain and Khadiza Tul Kobra both participated in the project. The repository-preparation responsibilities and attribution requirements are documented in [CONTRIBUTORS.md](CONTRIBUTORS.md). Original individual contributions should be confirmed by the collaborators, with appropriate acknowledgment of any other original contributors or source materials. Repository refactoring and documentation received AI assistance; the reported experimental results remain those of the original study.
