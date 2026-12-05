# Data Science from Zero, Taught Through Your Dissertation

*A complete course built around the project in this repo. Every step, every term, the alternatives, and why each choice was made. Numbers quoted come from your real results in `reports/tables/`.*

**How to use this course.** Read in order. Each chapter has: **Idea** (what it is), **Alternatives** (other ways), **In our project** (what we did and why), and **Pitfalls**. Chapter 17 is a glossary of every term. Chapter 18 gives exercises.

**Contents**
1. What is data science?
2. Framing the problem
3. Data: types, structure, quality
4. Exploratory data analysis (EDA) and cleaning
5. Validation, overfitting and data leakage (the heart of your project)
6. Feature engineering
7. Unsupervised learning: segmentation
8. Supervised learning: the algorithms
9. Imbalanced classes
10. Metrics
11. Hyper-parameters and tuning
12. Statistics for uncertainty
13. Interpretation and error analysis
14. Robustness over time
15. Engineering: pipelines, reproducibility, deployment
16. Ethics, privacy, communication
17. Glossary (A-Z)
18. Exercises and study path

---

# 1. What is data science?

**Idea.** Data science is the discipline of turning data into decisions using statistics, programming and domain knowledge. It sits where three things overlap: **mathematics/statistics** (what can be inferred and how sure are we), **computer science** (how to process data at scale and build models), and **domain expertise** (what the numbers mean in the real world, here: retail and international sales).

**Related terms.**
* **Artificial intelligence (AI)**: any technique making machines act "intelligently". **Machine learning (ML)** is the part of AI where programs *learn patterns from data* instead of being hand-coded with rules. **Deep learning** is ML with many-layer neural networks. **Data science** is broader than ML: it includes data collection, cleaning, analysis, visualisation, communication and engineering.
* **Statistics vs ML**: statistics emphasises inference and uncertainty (is this effect real?), ML emphasises prediction (how well does it work on new data?). Good data science uses both: our project predicts (ML) and reports confidence intervals and tests (statistics).

**Four kinds of analytics.**
1. **Descriptive**: what happened? (Revenue per month, orders by country.) Your EDA.
2. **Diagnostic**: why did it happen? (Why do Dec 2019 prices look 45 % lower?)
3. **Predictive**: what will happen / what is this? (Is this order international?) Your classifier.
4. **Prescriptive**: what should we do? (Which customers to target?) Your segments feed this.

**The lifecycle.** The standard process is **CRISP-DM** (Cross-Industry Standard Process for Data Mining): Business understanding → Data understanding → Data preparation → Modelling → Evaluation → Deployment, looping back whenever you learn something. Your repo mirrors it: notebooks 01 (data understanding), 02-03 (preparation), 04-06 (modelling), 06-07 (evaluation), `models/` (deployment artefact). Alternatives: KDD, OSEMN (Obtain, Scrub, Explore, Model, iNterpret), and modern MLOps loops. They all say the same: it is *iterative*, and most time goes to data, not algorithms.

**Types of learning.**
* **Supervised**: you have inputs X and a known answer y (the **label**/**target**), and learn the mapping X→y. Classification (y is a category, e.g. UK/ROW) or regression (y is a number, e.g. order value). Your classifier.
* **Unsupervised**: no label; find structure. Clustering (segments), dimensionality reduction (PCA), anomaly detection. Your segmentation.
* **Semi-supervised**: few labels, many unlabeled rows.
* **Self-supervised**: labels are created from the data itself (how large language models are trained).
* **Reinforcement learning**: an agent learns by trial and reward (games, robotics, ad bidding).

**Pitfall.** Treating "data science" as "run a model". In your project the biggest finding (leakage) was a *process* finding, not an algorithm finding.

---

# 2. Framing the problem

**Idea.** Before any code, answer: *What decision will this support? What exactly is predicted? For whom? How will success be measured? What is the baseline?* A badly framed problem gives a perfect solution to the wrong question.

**Key framing decisions in your project.**

1. **Business question.** "Can international demand be told apart from domestic demand, and what groups of markets/customers exist?" Two parts: **segmentation** (unsupervised) and **classification** (supervised).
2. **Target (label).** `IsROW` = 1 if the order's country is not the United Kingdom. "ROW" means *Rest of World*. Alternative targets: predict the *country* itself (multi-class, 38 classes, mostly tiny), predict *revenue* (regression), predict *churn*. We chose binary because (a) it matches the original study, (b) 38-class prediction with most countries having a handful of orders is unreliable.
3. **Unit of analysis.** The **row** of your final table. Options: a *line item* (a product on an invoice; original study), an *order/invoice*, a *customer*, a *country*. We chose the **order** because a basket is the natural thing that "looks domestic or international"; a single line (one product, one quantity) carries almost no information. Choosing the unit is one of the most consequential decisions: it decides what a "sample" is, how many you have (522,601 lines → 19,789 orders → 4,718 customers → 38 countries) and what must be kept together when splitting.
4. **Success metric.** Chosen *before* modelling. With 9.5 % positives, accuracy is useless (Chapter 10). We use PR-AUC as the main metric.
5. **Baseline.** The simplest sensible predictor to beat. Here: always predict the majority class (UK) → accuracy 0.905, PR-AUC 0.095. A model is only impressive relative to a baseline. The original study never reported one; the always-UK model scored 0.933 on its test set, which made "0.95" look much less impressive.
6. **Scope/time.** Original: December 2019 only. Better: all 12 months, because more data and no constant columns.

**Pitfalls.** Solving a convenient problem (e.g. line-level classification) whose answer nobody needs; choosing the metric after seeing results (a form of cheating); having no baseline.

---

# 3. Data: types, structure, quality

## 3.1 What is data?
**Data** is recorded observations. **Structured** data fits a table (rows, columns), your CSV. **Unstructured** data is text, images, audio. **Semi-structured**: JSON, logs. Your project is structured plus a text-like column (product names) that we turn into numbers.

**Terminology** (use these precisely):
* **Observation / sample / record / row / instance**: one unit (a line item, then an order).
* **Variable / feature / attribute / column / predictor / independent variable**: an input measured per row.
* **Target / label / response / dependent variable**: what we predict.
* **Dataset shape**: (rows, columns). Raw: (536,350, 8).

## 3.2 Types of variables
* **Numerical**: *continuous* (Price: any value) or *discrete* (Quantity: whole units).
* **Categorical**: *nominal* (Country: no order) or *ordinal* (e.g. "small<medium<large").
* **Binary**: two values (IsROW).
* **Date/time**: needs special handling (day of week, month, seasonality).
* **Identifier (ID)**: TransactionNo, CustomerNo, ProductNo. IDs *look* numeric but are labels, not quantities; averaging customer numbers is meaningless. They are also the source of your leakage.
* **Text**: ProductName.

**Scales of measurement**: nominal, ordinal, interval (differences meaningful: dates), ratio (true zero: Price, Quantity). The scale decides which statistics and plots are legitimate.

## 3.3 Keys and relationships
A **primary key** uniquely identifies a row; here a *line* is identified by (TransactionNo, ProductNo). A **foreign key** links tables. **Cardinality** describes relationships: one customer → many orders → many lines; one order → one customer; one customer → one country (found in notebook 01). That last fact (a **functional dependency** CustomerNo → Country) is exactly why using CustomerNo to predict Country is circular.

## 3.4 Data quality dimensions
Completeness (missing values), validity (price > 0), uniqueness (duplicates), consistency (same product, same name), accuracy (is it true?), timeliness (is it current?). Your cleaning audit addresses completeness, validity and uniqueness.

## 3.5 Where data comes from, and bias
Surveys, logs, databases, APIs, scraping, public repositories (Kaggle). Always ask how it was *generated*: **sampling bias** (only one retailer, one year), **survivorship bias** (only customers who kept buying), **measurement bias**. Your results describe *this retailer*, not "global markets". Report that honestly (Report §8).

---

# 4. Exploratory data analysis (EDA) and cleaning

**Idea.** EDA is looking at the data with summaries and plots *before* modelling, to find errors, understand distributions and generate hypotheses. It is where you earn trust in the data. Notebook 01.

## 4.1 First look
`shape`, `dtypes`, `head()`, `describe()`, missing counts, duplicate counts, ranges. Why: catches wrong types (dates stored as text), impossible values, and gives scale. Alternative: automatic profiling tools (the original used pandas-profiling). They are fast but tempt you to skip thinking; we use explicit checks so every decision is explainable.

## 4.2 Data types matter
`TransactionNo` and `ProductNo` are read as **strings**. Why: product codes like `85123A` carry letters; the original code removed non-digits, so `85123A` and `85123` became the same product and codes such as `POST` became empty. `Date` is parsed with an explicit format `%m/%d/%Y` (month/day/year); wrong formats silently swap day and month.

## 4.3 Duplicates
Exact repeated rows (5,200, ≈1 %). Remove if the repeat is a recording error. Caution: genuine repeated purchases can look like duplicates; here, identical TransactionNo+Product+Quantity+Price+Date+Customer rows repeating are treated as errors. Alternative: keep and aggregate. Decision recorded in the audit table.

## 4.4 Cancellations and returns
Invoice numbers starting with `C` have negative quantity: they are returns. They describe a different process (returns) than buying. 8,548 rows removed. Alternative: net them against the original purchase (needs matching logic) or model returns separately (a good extension).

## 4.5 Missing data
Types:
* **MCAR** (missing completely at random): no pattern.
* **MAR** (missing at random): depends on other observed variables.
* **MNAR** (missing not at random): depends on the missing value itself.

Handling options: **delete rows** (listwise), **delete columns**, **impute** (mean/median/mode, group-wise, k-nearest-neighbours, model-based like MICE), **add a "missing" indicator**. Here only 1 row lacked CustomerNo (after duplicates/cancellations), and we need the ID for grouping, so deletion is the simple, safe choice. Never impute an ID.

## 4.6 Outliers
An **outlier** is a value far from the rest. Detect with the IQR rule (beyond 1.5 × interquartile range), z-scores, robust z (median/MAD), isolation forest, or just plots. Treat by: keep (if real), cap/**winsorise**, transform (log), remove (if error), or use a robust model. Your data has a Quantity of 80,995 on one line. It was a real order that was later cancelled. We did *not* delete it blindly: tree models are insensitive to extreme values (they split on ranks), and the linear model uses `log1p`. Lesson: outliers are information first, errors second.

## 4.7 Distributions and transformations
Price, Quantity and LineValue are **right-skewed** (long tail to the right). Plot on a log scale. **Log transform** (`log1p(x)=ln(1+x)`, safe at 0) compresses the tail, helps linear models and distance-based clustering. Others: square root, Box-Cox/Yeo-Johnson (fit a power), rank/quantile transform. Trees do not need any of them.

## 4.8 Descriptive statistics
Mean (sensitive to outliers), **median** (robust), mode, variance/standard deviation, quantiles/percentiles, skewness (asymmetry), kurtosis (tail weight), **coefficient of variation** (sd/mean, scale-free; we used it to see that average unit price barely varies across countries, 4.8 %, so we excluded it from clustering).

## 4.9 Relationships between variables
* **Pearson correlation**: linear relationship, sensitive to outliers.
* **Spearman correlation**: monotonic relationship using ranks; robust. Used in notebook 01.
* **Cramér's V / χ²**: association between two categorical variables.
* Correlation ≠ causation. **Confounders** can create or hide associations.
* **Multicollinearity**: highly correlated features. Hurts the interpretability of linear models, not the accuracy of tree ensembles.

## 4.10 Choosing a plot
Histogram/KDE (one numeric distribution), bar chart (counts per category), line (time), scatter (two numerics), box/violin (distribution by group), heatmap (matrix such as correlations), small multiples. Avoid pie charts for many categories; always label axes; use a log axis for skewed counts (orders by country: UK dwarfs others).

## 4.11 What EDA told us (notebook 01)
1. 12 months of data, strong seasonality (Christmas items).
2. UK ≈ 90 % of orders → **imbalance**.
3. Each customer and each order has one country → **IDs are leaky**.
4. Skewed price/quantity → use robust models/transforms.
5. Prices drift in Nov-Dec 2019 (relative to each product's typical price they fall about 11 % and 45 %) → add drift-robust price features, validate over time.

**Pitfalls.** Cleaning using information from the test set; deleting outliers because they hurt the model; unlogged cleaning (you cannot defend it later).

---

# 5. Validation, overfitting and data leakage (the heart of your project)

## 5.1 Why we need to split data
A model can memorise its training data. What matters is performance on **new, unseen** data (**generalisation**). So we hold some data back.

* **Training set**: fit model parameters.
* **Validation set / cross-validation folds**: compare models, choose hyper-parameters.
* **Test (hold-out) set**: used *once* at the end for an honest final estimate. If you tune on it, it is no longer a test set.

## 5.2 Underfitting, overfitting, bias-variance
* **Underfitting** (high **bias**): model too simple (a straight line through a curve). Bad on train and test.
* **Overfitting** (high **variance**): model too flexible, fits noise. Great on train, worse on test.
* **Bias-variance trade-off**: expected error = bias² + variance + irreducible noise. Regularisation, simpler models, more data, bagging reduce variance; richer models, boosting reduce bias.
* A **learning curve** (notebook 07) shows score vs training size and diagnoses which problem you have. Ours rises slowly from PR-AUC 0.43 (10 % of customers) to 0.55 (100 %): more data would help modestly.

## 5.3 Splitting methods
| Method | How | Use when |
|---|---|---|
| Hold-out | one random split (e.g. 80/20) | big data, quick |
| **k-fold CV** | split into k parts, train on k−1, test on 1, rotate | small/medium data |
| **Stratified k-fold** | keep class proportions in each fold | imbalanced classes |
| **Group k-fold** | all rows of a group stay together | correlated rows (customers) |
| **Stratified group k-fold** | both | **our case** |
| Leave-one-out | k = n | tiny data; high variance |
| **Time-series split / out-of-time** | train on past, test on future | temporal data |
| Nested CV | inner loop tunes, outer loop evaluates | unbiased tuning estimate |
| Bootstrap | resample with replacement | uncertainty (Chapter 12) |

We used `StratifiedGroupKFold(5)` grouped by `CustomerNo`, plus a customer-disjoint 20 % hold-out, plus an out-of-time check.

## 5.4 Data leakage
**Definition.** Leakage is when information that would *not be available at prediction time* (or information from the test set) influences training. It produces optimistic scores that collapse in real use. It is the single most common serious error in applied ML.

**Types, with your examples:**
1. **Target leakage**: a feature is (nearly) the answer. `CustomerNo` and `TransactionNo` map to exactly one country.
2. **Train-test contamination**: test rows influence training. Row-level random split puts the *same customer's/order's* rows on both sides: 99.9 % of test rows belonged to a customer already in training.
3. **Preprocessing leakage**: fitting scalers, PCA, TF-IDF, imputers or SMOTE on all data before splitting. The original fitted PCA before the split. Fix: put every data-dependent step **inside a pipeline** fitted on training folds only.
4. **Temporal leakage**: using the future to predict the past (random splits of time data). Fix: out-of-time validation.
5. **Tuning leakage**: choosing hyper-parameters on the test set, or SMOTE-resampling before CV so synthetic copies of validation points sit in training folds.
6. **Duplicate/near-duplicate leakage**: same item twice across the split.

**How to detect it.** Suspiciously high scores; one feature dominating importance; performance collapsing under a stricter split (our notebook 02: 0.999 → 0.54 ROC-AUC); asking "would I have this value at prediction time?"; unit tests (`tests/test_no_leakage.py`).

**The 2×2 experiment (notebook 02).** IDs on/off × random/grouped split. Only "no IDs + grouped split" is honest (ROC-AUC 0.606 on that tiny December design). It is a template for debugging any suspiciously good model: change one thing at a time.

## 5.5 Pipelines
A **pipeline** chains preprocessing and model so that `fit` learns everything from training data only and `predict` applies the learned transformations. Benefits: prevents leakage, reproducible, deployable as one object. Use `sklearn.pipeline.Pipeline` (and `imblearn.pipeline.Pipeline` when resampling, because resampling must apply only at fit time).

---

# 6. Feature engineering

**Idea.** A **feature** is a measurable input. **Feature engineering** creates informative features from raw columns. For tabular data it often matters more than the algorithm: in your project, adding product-mix information lifted PR-AUC from ≈0.3 to ≈0.49.

## 6.1 Aggregation (changing the unit)
Lines → orders with `groupby`: counts (n_lines), sums (total_qty, total_value), means/medians/min/max/std of price and quantity. Different aggregates capture different aspects: mean (typical), max (extremes, bulk), std (variety). Shares such as `share_pack_qty` (fraction of lines with quantity a multiple of 6 and ≥ 6) encode *wholesale pack behaviour*, which was the second-most important numeric feature.

## 6.2 Date features
Day of week, day of month, month, weekend flag, days since start, holiday flags. Cyclical encodings (sine/cosine of day-of-week) avoid fake gaps between Sunday and Monday. Careful: absolute time features may not generalise to the future.

## 6.3 Relative / normalised features
`rel_price = Price / median price of the same product that month`. Why: absolute price drifts over time and varies by product mix; the ratio removes drift. This is **normalisation by group**, a powerful and common trick. It uses no labels, so it is not leakage.

## 6.4 Encoding categorical variables
* **One-hot encoding**: one 0/1 column per category. Fine for few categories; explodes for IDs (the original had ~3,700 columns for 24,816 rows).
* **Ordinal/label encoding**: integers; only for ordered categories (or trees, with care).
* **Target (mean) encoding**: replace a category by the mean target. Powerful but leaks unless computed out-of-fold.
* **Frequency/count encoding**, **hashing**, **learned embeddings** (neural nets).
* **Rare-category grouping**: merge tiny categories into "Other".

Our approach: no categorical IDs; text handled with TF-IDF.

## 6.5 Text features
* **Bag-of-words (BoW)**: count words/tokens per document. Here a "document" is an order and tokens are product codes or name words.
* **TF-IDF**: **T**erm **F**requency × **I**nverse **D**ocument **F**requency = `tf × log(N/df)`; weights terms frequent in a document but rare overall. `sublinear_tf` uses `1+log(tf)`. `min_df=15` drops tokens in fewer than 15 documents, limiting vocabulary and noise.
* **SVD/LSA** (`TruncatedSVD`): compress a huge sparse TF-IDF matrix to ~30 dense components. Fast, but lost information: PR-AUC 0.445 vs 0.490 for full sparse.
* **Embeddings** (word2vec, sentence transformers, product2vec): dense learned vectors; a good next step.
* **Sparse matrix**: stores only non-zeros; essential for TF-IDF. XGBoost, LightGBM, Random Forest and Logistic Regression accept it.

Why codes *and* words? Codes identify exact items; words generalise across items ("christmas", "vintage").

## 6.6 Scaling
* **Standardisation** (z-score): (x − mean)/sd. Needed by linear models, K-means, PCA, SVM, kNN, neural nets (distance- or gradient-based).
* **Min-max**: to [0,1]. Sensitive to outliers.
* **Robust scaling**: median/IQR.
* Trees do not need scaling.

We use `log1p` then standardisation for Logistic Regression and clustering.

## 6.7 Keyword/domain features
Hand-made features from domain knowledge (share of Christmas, kitchen, bags... product names). Cheap, interpretable; `kw_kitchen` ranked in the top 4.

## 6.8 Feature selection
* **Filter**: rank by a statistic independent of the model (univariate ROC-AUC in notebook 03; correlation; mutual information; χ²).
* **Wrapper**: search subsets by retraining (forward/backward selection, RFE). Costly.
* **Embedded**: the model selects (L1/Lasso, tree importance).
Why we mostly did not select: boosted trees ignore useless features, regularisation handles the rest, and selection done wrongly (on all data) is leakage.

## 6.9 Dimensionality reduction
* **PCA (principal component analysis)**: rotates data to orthogonal axes ordered by variance explained; keep the top components. Needs scaled input. Unsupervised: maximises variance, *not* class separation.
* **LDA** (linear discriminant analysis) is supervised.
* **t-SNE, UMAP**: non-linear maps for visualisation only.
* **Autoencoders**: neural compression.

In our project: PCA as preprocessing *did not help* (XGBoost PR-AUC 0.319 → 0.277); we use PCA for 2-D pictures of clusters, which is its best use here. The original attributed PCA's poor result to "too little data"; the real reasons are structural (Chapter 8/notebook 05).

## 6.10 Curse of dimensionality
With many features, points become equally far apart, distance-based methods degrade, and overfitting risk grows. One reason we use tree ensembles/regularisation for the 1,700+ sparse columns.

**Pitfalls.** Features computed with future information; encoding IDs; scaling before splitting; selecting features using the whole dataset.

---

# 7. Unsupervised learning: segmentation

**Idea.** With no label, we ask: which rows are similar? **Clustering** partitions data into groups so that rows within a group are more alike than rows across groups. **Market segmentation** in marketing means splitting customers/markets into groups that respond similarly to offers. Notebook 04.

## 7.1 Distance and similarity
Clustering needs a notion of closeness. **Euclidean distance** (straight line), Manhattan (sum of absolute differences), cosine (angle; good for text), Gower (mixed types). Because distance adds up feature differences, features must be on comparable scales: hence `log1p` + standardisation.

## 7.2 Algorithms
**K-means.** Choose k; place k centroids; assign each point to its nearest centroid; recompute centroids as cluster means; repeat until stable. It minimises the within-cluster sum of squares (**inertia**): `Σ ||x − μ_cluster||²`. Strengths: fast, simple. Limits: needs k, assumes round similar-size clusters, sensitive to scale/outliers, depends on starting points (so use `n_init` many restarts and a fixed `random_state`; K-means++ initialisation spreads starting points).

**Hierarchical (agglomerative).** Start with every point alone, repeatedly merge the closest clusters; the result is a tree (**dendrogram**). **Ward linkage** merges the pair that least increases total variance. No need to choose k in advance (cut the tree anywhere). Good for small data such as our 20 markets; we used it as a sanity check.

**Gaussian mixture models (GMM).** Soft clustering: each cluster is a bell-shaped (Gaussian) distribution; points have probabilities of membership; fitted by the EM algorithm; choose components by **BIC/AIC**.

**DBSCAN/HDBSCAN.** Density-based: clusters are dense regions; points in sparse areas are noise. Finds arbitrary shapes; needs a radius/density setting. Good when clusters are not round or outliers matter.

**Others:** K-medoids (uses real points as centres, robust), spectral clustering, self-organising maps, K-prototypes (mixed data).

**Why K-means for us.** RFM data are continuous, roughly blob-shaped after log-scaling, with thousands of points: K-means was best on silhouette and Davies-Bouldin vs Ward and GMM (0.317 vs 0.215 vs 0.145 silhouette).

## 7.3 Choosing k
No single truth; combine evidence:
* **Elbow method**: plot inertia vs k; look for the bend. Often ambiguous.
* **Silhouette score** (−1 to 1): for each point, (b − a)/max(a, b), with a = mean distance to its own cluster, b = mean distance to the nearest other cluster. Higher is better; above 0.5 is strong, 0.25-0.5 weak-to-moderate. Ours: 0.29-0.32 → modest structure.
* **Davies-Bouldin index**: average similarity between each cluster and its most similar one; lower is better.
* **Calinski-Harabasz**: between/within variance ratio; higher is better. **Gap statistic**: compares with random reference data.
* **Stability**: re-cluster on bootstrap/sub-samples and compare labels with the **Adjusted Rand Index (ARI)**: 1 = identical, 0 = chance. RFM k=4: 0.93 (very stable). Countries k=4: 0.65 ± 0.33 (unstable, because 80 % of 20 points is 16 markets).
* **Business usefulness**: can the groups be named and acted on? k=2 had the best RFM silhouette (0.40) but only splits active/inactive; k=4 gives four actionable groups.

## 7.4 RFM analysis
**Recency** (days since last purchase), **Frequency** (number of orders), **Monetary** (total spend). A classic, interpretable behavioural summary. Alternatives: RFM quintile scoring (1-5 scores combined), CLV (customer lifetime value) models like BG/NBD + Gamma-Gamma, and cohort analysis. We cluster log-scaled R, F, M. Result: Champions (19.5 % of customers, 64 % of revenue): the **Pareto principle**.

## 7.5 Market (country) segmentation specifics
Only 20 eligible markets (≥ 10 orders, ≥ 4 customers) because a country with one customer is just that customer. UK excluded: it is 90 % of the business and would be a cluster of one. The result is *descriptive*, not an eternal truth: stability was moderate and some profiles hinge on a few accounts. Honest reporting of that is part of the method.

## 7.6 Interpreting clusters
Profile each cluster (medians/means of original variables, heatmap of z-scores), name it, size it (customers, revenue share), and test its stability. Clusters are hypotheses about structure, not facts. Our naming used reproducible rules based on cluster statistics instead of hand-assigning labels to arbitrary cluster ids (ids change between runs).

## 7.7 Testing association (χ² and Cramér's V)
Is segment membership related to UK/ROW? Build a contingency table and run a **χ² test of independence**: p-value = probability of such a table if there were no association. With 4,718 customers the test is significant (p = 0.015) but the **effect size** **Cramér's V** = 0.047 is negligible. Lesson: with large samples almost everything is "significant"; always report effect size.

---

# 8. Supervised learning: the algorithms

## 8.1 The learning problem
Given pairs (x, y) find a function f with f(x) ≈ y that works on new x. Two parts: a **model family** (what shapes f can take) and a **loss function** (how wrong a prediction is) minimised by an **optimisation** procedure. **Parameters** are learned (coefficients, tree splits). **Hyper-parameters** are set by you (tree depth, learning rate).

**Probabilistic classification.** Most models output P(y=1|x). A **decision threshold** converts it to a class (default 0.5, but not sacred: Chapter 9/10).

## 8.2 Baselines
* **Dummy classifier (prior)**: predicts the training class proportion. Defines "no skill": PR-AUC = base rate 0.095, ROC-AUC 0.5.
* Simple rules or a single feature are also baselines. Always start here.

## 8.3 Logistic regression
Despite the name, a classifier. It models the log-odds as linear: `log(p/(1−p)) = β0 + β1x1 + …`; `p = 1/(1+e^−z)` (sigmoid). Loss: **log loss** (cross-entropy). Fitted by gradient methods. **Regularisation** adds a penalty to keep coefficients small: L2 (ridge), L1 (lasso, sets some to 0), elastic net; parameter `C` = inverse strength. Strengths: fast, interpretable, works with sparse text, strong baseline. Limits: linear in its inputs (no interactions unless you add them). In our results it matched the boosted trees on sparse product features (PR-AUC 0.488): a reminder that complex ≠ better.

## 8.4 Decision trees
Repeatedly split data on a feature threshold to make groups purer. **Impurity**: Gini = 1 − Σ pₖ², or entropy = −Σ pₖ log pₖ. Greedy: pick the best split now. Deep trees overfit; limit `max_depth`, `min_samples_leaf`. Pros: interpretable, no scaling, handle non-linearity and interactions, robust to outliers. Cons: unstable, overfit.

## 8.5 Ensembles: the big idea
Combine many weak/diverse models to get a better one.
* **Bagging** (bootstrap aggregating): train models on bootstrap samples, average. Reduces variance.
* **Boosting**: train models sequentially, each correcting the previous errors. Reduces bias (and with care variance).
* **Stacking**: a meta-model learns how to combine base models' predictions.
* **Voting/averaging**: hard (majority) or soft (average probabilities). Ours: soft voting.

## 8.6 Random Forest
Bagging of deep trees plus **random feature subsets** at each split (`max_features`) to decorrelate trees. Hyper-parameters: `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`, `class_weight`. Robust, few knobs, **out-of-bag** error for free. Probabilities are averages of leaf proportions (can be coarse). With default threshold it was very conservative on our imbalanced data (recall 0.19).

## 8.7 Extra Trees
Like Random Forest but picks split thresholds at random: more randomisation, faster, sometimes smoother. Tested; slightly lower than RF here.

## 8.8 Gradient boosting
Build an additive model `F(x) = Σ η · treeₘ(x)`: each new small tree fits the **negative gradient** of the loss (the residual-like direction in which loss falls fastest). **Learning rate η** (shrinkage) scales each tree; lower η needs more trees but generalises better. Other knobs: `n_estimators`, `max_depth`, `subsample` (stochastic boosting), `min_samples_leaf`.

**Implementations:**
* **sklearn GradientBoostingClassifier** (the original "GB"): exact, slow, no native class weights (we added sample weights).
* **HistGradientBoosting**: bins features into 255 histograms: much faster; native missing values; inspired by LightGBM.
* **XGBoost**: regularised boosting (L1/L2 penalties `reg_alpha`, `reg_lambda`, `gamma` minimum split gain, `min_child_weight`), second-order gradients, sparse-aware, `scale_pos_weight` for imbalance, `colsample_bytree` for feature subsampling.
* **LightGBM**: histogram-based, **leaf-wise** tree growth (deeper where it helps) and **GOSS/EFB** speed-ups; parameters `num_leaves` (main complexity knob), `min_child_samples`. Fast and often best on tabular data. Best single model here (PR-AUC 0.505 tuned).
* **CatBoost**: handles categorical features natively with ordered boosting. A candidate when you have many categorical columns (not needed here).

## 8.9 Other families (not used, and why)
* **k-nearest neighbours**: classify by the closest examples; needs scaling; slow on big data; poor in high dimensions.
* **Naive Bayes**: assumes feature independence; very fast baseline for text.
* **Support vector machines (SVM)**: maximum-margin hyperplane, kernels for non-linearity; scale poorly beyond ~50k rows and give no direct probabilities.
* **Neural networks / MLP / TabNet / transformers for tables**: flexible; need more data and tuning; on tabular data gradient boosting usually wins or ties. Great for images/text/audio.
* **Generalised additive models, explainable boosting machines**: interpretable non-linear models: a good compromise if explanations matter more than the last 1 %.

## 8.10 Why this lineup
The original had RF, GB, XGB. We kept them (to compare fairly), added: Logistic Regression (strong, simple, fast), Extra Trees, HistGradientBoosting, LightGBM (modern, fast), and an ensemble (diverse errors average out). The empirical result: top models tie within noise; ensembling gave a small, real gain (OOF PR-AUC 0.519 vs 0.505 best single).

## 8.11 "No free lunch" and model choice
No algorithm is best on every problem. Choose by: data size, feature types, need for interpretability, training/prediction speed, and **evidence from properly validated experiments**, not reputation.

---

# 9. Imbalanced classes

**The problem.** 9.5 % of orders are ROW. A model can be 90.5 % accurate by always saying "UK" (the **accuracy paradox**). Many algorithms optimise average loss, so they under-serve the rare class.

**Remedies:**
1. **Pick the right metrics** (PR-AUC, recall/precision, MCC). First and most important.
2. **Class weights / cost-sensitive learning**: penalise errors on the rare class more (`class_weight='balanced'` = n/(2·n_class); XGBoost `scale_pos_weight` = negatives/positives ≈ 9.5). Cheap, no synthetic rows.
3. **Threshold moving**: keep a model that ranks well and choose the cut-off to match costs. Free and often as good as resampling.
4. **Random oversampling**: duplicate minority rows. **Random undersampling**: drop majority rows (loses data).
5. **SMOTE** (Synthetic Minority Over-sampling TEchnique): create new minority points by interpolating between a minority point and one of its k nearest minority neighbours. Variants: Borderline-SMOTE, ADASYN, SMOTE-NC (mixed data), SMOTE-Tomek.
6. **Ensemble imbalance methods**: balanced random forest, EasyEnsemble.
7. **Anomaly-detection framing** for extreme imbalance (<1 %).
8. **Collect more minority data.**

**Cautions about SMOTE.** It interpolates in feature space: meaningless for one-hot IDs/sparse text, and unrealistic for correlated features. It must happen **inside** each training fold only (otherwise synthetic neighbours of validation points leak). It changes predicted probabilities (they no longer reflect real prevalence).

**What we found (notebook 05).** Ranking quality (PR-AUC) barely moved with class weights and *dropped* with SMOTE (XGBoost 0.449 → 0.404). What weighting changes is where the 0.5 cut-off falls (mean predicted probability of ROW 0.09 unweighted vs 0.27-0.37 weighted; the true rate is 0.095). After tuning thresholds the strategies tie. So: class weights + tuned threshold, no SMOTE.

**Probability calibration** matters after weighting (Chapter 13).

---

# 10. Metrics

## 10.1 The confusion matrix
For the positive class (ROW): **TP** (ROW predicted ROW), **FP** (UK predicted ROW), **FN** (ROW predicted UK), **TN** (UK predicted UK). On the hold-out at threshold 0.61: TN 3,395, FP 187, FN 176, TP 200.

## 10.2 Threshold-based metrics
* **Accuracy** = (TP+TN)/all = 0.908. Misleading when imbalanced (the always-UK model: 0.905).
* **Precision** (positive predictive value) = TP/(TP+FP) = 0.517: of orders flagged ROW, how many truly are.
* **Recall** (sensitivity, TPR) = TP/(TP+FN) = 0.532: of true ROW orders, how many we found.
* **Specificity** (TNR) = TN/(TN+FP). **False positive rate** = 1 − specificity.
* **F1** = harmonic mean of precision and recall = 2PR/(P+R) = 0.524; **Fβ** weights recall more (β>1) or precision more (β<1).
* **Balanced accuracy** = (recall + specificity)/2 = 0.740 (0.5 for a dummy).
* **MCC** (Matthews correlation coefficient): −1..1, uses all four cells; robust under imbalance: 0.474.
* **Cohen's kappa**, **G-mean**, **Youden's J** are alternatives.

## 10.3 Threshold-free (ranking) metrics
* **ROC curve**: TPR vs FPR across all thresholds; **ROC-AUC** = probability a random positive is scored above a random negative. 0.5 = random, 1 = perfect. Not sensitive to class prevalence (can look flattering when positives are rare).
* **Precision-recall curve** and **PR-AUC / average precision (AP)**: focuses on the positive class; its baseline equals the prevalence (0.095). **Preferred under imbalance**, hence our primary metric (0.559 hold-out).

## 10.4 Probability-quality metrics
* **Log loss**: penalises confident wrong probabilities.
* **Brier score** = mean (p − y)²: lower is better (0.096 raw, 0.060 after isotonic calibration).
* **Calibration curve**: predicted probability vs observed frequency.

## 10.5 Choosing the threshold
Maximise F1 on **out-of-fold training predictions** (0.61), or choose by business cost: if a missed international order costs c_FN and a false alarm c_FP, choose the threshold minimising `c_FN·FN + c_FP·FP`. Never choose it on the test set.

## 10.6 Regression metrics (for completeness)
MAE, MSE/RMSE, R², MAPE, median absolute error. Not needed here but standard for numeric targets (e.g. predicting order value).

## 10.7 Multi-class
Macro (average over classes), micro (pool all decisions), weighted averages of precision/recall/F1.

## 10.8 Clustering metrics
Internal (no labels): silhouette, Davies-Bouldin, Calinski-Harabasz. External (with reference labels): ARI, NMI, purity. Stability: ARI under resampling.

---

# 11. Hyper-parameters and tuning

**Hyper-parameter** = a setting chosen *before* training (learning rate, depth, number of trees, regularisation strength `C`, number of clusters k). **Parameters** are learned (weights, splits).

## 11.1 Search strategies
* **Manual**: experience-driven.
* **Grid search** (`GridSearchCV`): try every combination. The original did this. Cost grows exponentially with the number of hyper-parameters and wastes trials on unimportant ones.
* **Random search** (`RandomizedSearchCV`): sample combinations from distributions. Bergstra & Bengio showed it finds good settings with far fewer trials because usually only a few hyper-parameters matter. **Our choice**: 5-10 candidates per model with a 3-fold grouped CV.
* **Bayesian optimisation** (Optuna, Hyperopt, scikit-optimize): uses past trials to pick the next promising ones (TPE, Gaussian processes). Best when each trial is expensive.
* **Successive halving / Hyperband**: start many candidates cheaply, keep the best, give them more resources.
* **AutoML** (auto-sklearn, FLAML, AutoGluon, Azure AutoML): automates model + tuning.

## 11.2 Distributions
Continuous scale-free values (learning rate, regularisation) use **log-uniform** sampling (`loguniform(0.02, 0.2)`); counts use integer ranges (`randint`).

## 11.3 What the main knobs do (boosting)
* `n_estimators` × `learning_rate`: trade-off; lower rate needs more trees. Use **early stopping** on a validation fold in production.
* `max_depth` / `num_leaves`: tree complexity: too high overfits.
* `subsample`, `colsample_bytree`: random row/column sampling per tree: regularisation and speed.
* `min_child_weight` / `min_child_samples` / `min_samples_leaf`: minimum evidence for a leaf.
* `reg_lambda`, `reg_alpha`, `gamma`: penalties on leaf weights/splits.

## 11.4 Tuning rules
1. Tune on training data only, with the **same grouped folds structure** as evaluation.
2. Score with the metric you care about (PR-AUC), not accuracy.
3. Keep resampling inside the pipeline.
4. **Re-evaluate** the tuned model on untouched data. The original printed tuned parameters and never re-tested them.
5. The best CV score is **optimistically biased** (you picked the max of noisy scores). Nested CV or a separate hold-out gives an honest figure.
6. Expect modest gains: for us tuning moved PR-AUC by −0.003 to +0.012, below the fold noise (±0.11). Time is usually better spent on features and validation.

---

# 12. Statistics for uncertainty

A single number (PR-AUC 0.559) hides how much it would change with different data. Quantify it.

## 12.1 Sampling variability, standard error
Metrics computed on a sample estimate the true value. The **standard deviation across CV folds** (±0.11) shows how unstable PR-AUC is with few positives (413 ROW customers). The **standard error** shrinks with more data.

## 12.2 Confidence intervals and the bootstrap
A **95 % confidence interval** is a range produced by a procedure that covers the true value 95 % of the time. The **bootstrap**: resample the test data with replacement many times, recompute the metric each time, and take the 2.5th and 97.5th percentiles. Assumption-free and works for any metric (AUC, F1, MCC).

**Cluster bootstrap.** Orders of one customer are correlated; resampling rows would understate uncertainty. We resample **customers** (keeping all their orders). Result: ROC-AUC 0.858 [0.822, 0.889], PR-AUC 0.559 [0.458, 0.656].

## 12.3 Hypothesis testing
* **Null hypothesis** H0 (no effect/difference); **p-value** = probability of data at least this extreme if H0 were true; small p (< 0.05) → reject H0. A p-value is *not* the probability H0 is true, and it says nothing about size.
* **Type I error** (false positive finding), **Type II** (missed effect), **power** = 1 − Type II.
* **Effect size** (Cramér's V, Cohen's d, difference in AUC) answers "how big?".
* **Multiple comparisons**: testing many things inflates false positives; adjust (Bonferroni, Holm, Benjamini-Hochberg).
* Common tests: t-test, Mann-Whitney U (non-parametric), χ² (categorical association), ANOVA, **McNemar** (paired classifier accuracy), **DeLong** (compare correlated ROC-AUCs), paired bootstrap.

**Our paired bootstrap.** To compare two models on the *same* customers, resample customers once and compute the *difference* in PR-AUC; the CI of the difference tells whether it is real. Result: the ensemble beats XGBoost (+0.034, CI 0.018 to 0.052) but not LightGBM (+0.012, CI −0.005 to 0.027). So we claim "the ensemble is better than most single models, indistinguishable from LightGBM."

## 12.4 Reporting practice
Report estimates with intervals, state the test set size and prevalence, say which comparisons are significant, and avoid over-reading differences smaller than the noise.

## 12.5 Bayesian view (brief)
Instead of a single estimate, a **posterior distribution** expresses belief after seeing data; **credible intervals** give direct probability statements. Useful with little data.

---

# 13. Interpretation and error analysis

## 13.1 Why interpret?
Trust, debugging (leakage shows up as a silly top feature), regulation, and insight. Distinguish **global** (what the model uses overall) from **local** (why this one prediction).

## 13.2 Feature importance
* **Impurity-based** (tree "gain"/"split"): fast but biased toward high-cardinality/continuous features.
* **Permutation importance**: shuffle one feature, measure the metric drop on held-out data. Model-agnostic, honest. We shuffled the whole TF-IDF block jointly: product mix 0.076 PR-AUC drop vs next feature 0.016. Caveat: correlated features share credit.
* **Coefficients** (linear models) and **drop-column importance** (retrain without the feature).

## 13.3 SHAP
**Shapley values** (from game theory) fairly split a prediction among features by averaging their marginal contributions across feature orderings. **SHAP** computes them efficiently (TreeSHAP for trees). Each prediction = base value + Σ SHAP values. Plots: **beeswarm** (global impact and direction), bar (mean |SHAP|), **dependence** (feature vs its SHAP), **waterfall/force** (one prediction). Pros: local+global, consistent. Cons: correlated features, cost, explains the model not causality.

## 13.4 Other tools
**Partial dependence (PDP)** and **ICE** (average/individual effect of a feature), **accumulated local effects (ALE)**, **LIME** (local linear surrogate), surrogate decision trees, counterfactual explanations ("what would change the prediction?").

## 13.5 Calibration
A calibrated model's predicted 30 % corresponds to 30 % observed. Class weighting distorts probabilities (Brier 0.096). Fix with **Platt scaling** (logistic fit) or **isotonic regression** (monotone step function), fitted on held-out/out-of-fold predictions. Brier fell to 0.060; PR-AUC changed slightly (0.559 → 0.537) because isotonic creates ties. Calibration matters when you use probabilities as risks, not only ranks.

## 13.6 Error analysis
Look at *where* the model fails: by group (recall: Germany 0.63, France 0.53, Australia 0/8, EIRE 1/7), by size (very small orders), by time, and at false positives (UK wholesale customers who look international). This guides new features and honest limits.

## 13.7 Learning curves and the data question
Score vs training size separates "need more data" from "need better features/model" (notebook 07).

---

# 14. Robustness over time

* **Distribution shift**: training and future data differ. **Covariate shift** (inputs change: price drop), **label shift** (class mix changes), **concept drift** (relationship X→y changes).
* **Out-of-time validation**: train on the past, test on the future. We trained on orders before 1 Sep 2019 and tested on later orders from *unseen* customers: ROC-AUC 0.806 (CI 0.749-0.862), PR-AUC 0.435. This is lower than the random-customer hold-out (0.858/0.559): the realistic number.
* **Monitoring** in production: input drift (PSI, KS test), prediction drift, performance when labels arrive, scheduled retraining.
* **Drift-robust features**: relative price (price ÷ product's monthly median).
* **Seasonality**: Christmas products dominate Q4; validate across seasons if you can.

---

# 15. Engineering: pipelines, reproducibility, deployment

## 15.1 Reproducibility
Fixed **random seeds** (`random_state=42`), pinned dependency versions (`requirements.txt`), deterministic splits, saved result tables, executed notebooks, and a single `run_all.py`. Report which library versions you used (the original's 0.95 could not be reproduced exactly, a typical symptom of unpinned environments).

## 15.2 Code organisation
Notebooks for narrative and exploration; reusable logic in a package (`src/gms/`): data, features, modeling, evaluation, segmentation. Why: testable, importable, no copy-paste. **Caching** (`cached()`) avoids re-running a 1-hour tuning step.

## 15.3 Testing
**Unit tests** (`pytest`) assert invariants: no identifier is a model input; CV folds are customer-disjoint; hold-out stratified. Data tests (schema, ranges), and regression tests for metrics are good additions.

## 15.4 Version control and collaboration
**Git**: commits, branches, pull requests; `.gitignore` for raw data, caches and models; never commit secrets. **GitHub Actions** can run tests/linting on each push (CI).

## 15.5 Experiment tracking
**MLflow**, Weights & Biases, or DVC record parameters, metrics, artefacts and data versions per run. In this repo, CSV result tables serve the purpose; at scale use MLflow (native in Databricks).

## 15.6 Scaling up
pandas fits in memory; for larger data: **Polars/DuckDB**, **Spark/PySpark** (Databricks, Fabric), Dask. Format choice: CSV (text, slow) vs **Parquet** (columnar, compressed; used for `orders.parquet`) vs **Delta Lake** (Parquet + transactions and versioning).

## 15.7 Deployment patterns
* **Batch scoring**: score new orders nightly (our saved `final_ensemble.joblib`).
* **Real-time API**: FastAPI/Flask behind a container.
* **Managed**: Azure ML / Databricks Model Serving / SageMaker.
Package the *whole pipeline* so preprocessing is identical at serving time (**training-serving skew** is a classic bug). Add input validation, logging, versioned models and rollback.

## 15.8 MLOps
CI/CD for models, feature stores, model registry, monitoring, retraining triggers, governance. A medallion layout (bronze raw → silver cleaned → gold features) is the Azure/Databricks way of the same data steps you wrote in notebooks 01-03.

---

# 16. Ethics, privacy, communication

* **Privacy**: customer numbers are personal data under GDPR (you now live in Germany/EU): minimise, pseudonymise, secure, and justify use. Do not publish raw customer data.
* **Fairness**: segmentation or scoring by country can lead to unequal treatment (pricing, service). Check for disparate impact; use features that reflect behaviour, not protected traits.
* **Responsible claims**: do not generalise one retailer's data to "global markets"; show uncertainty; do not hide negative or surprising results (your leakage finding is the most valuable result).
* **Communication**: structure reports as question → data → method → results → limitations → recommendation. Lead with the answer; show a baseline; use clear charts; state limitations. Tailor depth to the audience (executives need decisions, peers need methods).
* **Reproducible science**: share code and instructions (this repo).

---

# 17. Glossary (A-Z)

**Accuracy** share of correct predictions. **AdaBoost** early boosting algorithm reweighting misclassified samples. **Agglomerative clustering** bottom-up hierarchical clustering. **AIC/BIC** model-selection criteria penalising complexity. **ARI** Adjusted Rand Index, agreement between two clusterings corrected for chance. **AUC** area under a curve. **Autoencoder** network that compresses and reconstructs inputs. **Bagging** bootstrap aggregating. **Baseline** simplest reference model. **Batch** group of samples processed together; also batch scoring. **Bayes' theorem** P(A|B)=P(B|A)P(A)/P(B). **Bias** (statistical) systematic error; (model) error from too-simple assumptions. **Bias-variance trade-off** balance between under- and overfitting. **Binary classification** two classes. **Bootstrap** resampling with replacement. **Boosting** sequential ensemble correcting errors. **Brier score** mean squared error of probabilities. **Calibration** agreement between predicted probabilities and frequencies. **Categorical variable** takes category values. **Centroid** cluster centre. **Class imbalance** unequal class frequencies. **Class weight** extra penalty for errors on a class. **Classification** predicting categories. **Clustering** grouping similar rows. **Coefficient of variation** sd/mean. **Confidence interval** range of plausible values for a quantity. **Confounder** variable influencing both cause and effect. **Confusion matrix** table of TP/FP/FN/TN. **Correlation** strength of association. **Cost-sensitive learning** errors with different costs. **Cramér's V** effect size for categorical association. **Cross-validation** rotating train/validation splits. **Curse of dimensionality** problems of many features. **Data drift** change in input distribution. **Data leakage** unavailable information influencing training/evaluation. **Data pipeline** automated data flow. **DBSCAN** density-based clustering. **Decision threshold** probability cut-off for class 1. **Decision tree** recursive splitting model. **Dendrogram** tree of hierarchical merges. **Dimensionality reduction** fewer features preserving information. **Dummy classifier** no-skill baseline. **EDA** exploratory data analysis. **Elbow method** choosing k from inertia bend. **Embedding** dense learned vector representation. **Ensemble** combination of models. **Entropy** impurity/uncertainty measure. **Epoch** one pass over training data (neural nets). **Estimator** object with fit/predict in scikit-learn. **Extra Trees** extremely randomised trees. **F1 score** harmonic mean of precision and recall. **False negative/positive** missed/spurious detection. **Feature** input variable. **Feature engineering** creating features. **Feature importance** contribution of a feature. **Fold** one part of a CV split. **Functional dependency** one column determines another. **Gini impurity** 1−Σp². **Gradient boosting** boosting using loss gradients. **Gradient descent** iterative loss minimisation. **Grid search** exhaustive hyper-parameter search. **Group k-fold** CV keeping groups intact. **Hierarchical clustering** tree-based clustering. **Hold-out set** untouched final test data. **Hyper-parameter** setting chosen before training. **Imputation** filling missing values. **Inertia** within-cluster sum of squares. **Interquartile range (IQR)** Q3−Q1. **Isotonic regression** monotone calibration method. **k-fold** see Fold. **K-means** centroid clustering. **kNN** nearest-neighbour model. **L1/L2 regularisation** penalties on |w| / w². **Label** target value. **Learning curve** score vs training size. **Learning rate** step size in boosting/gradient descent. **LightGBM** fast histogram boosting library. **Log loss** cross-entropy for probabilities. **Logistic regression** linear model for class probability. **Log transform** compress right skew. **Loss function** measure minimised in training. **MAE/MSE/RMSE** regression errors. **MCC** Matthews correlation coefficient. **Mean/median/mode** averages. **Metric** score used to evaluate. **MLOps** operating ML in production. **Multicollinearity** correlated predictors. **Nested CV** tuning inside evaluation loop. **Normalisation** rescaling (also: scaling by group). **Null hypothesis** assumption of no effect. **One-hot encoding** binary column per category. **Out-of-bag** samples left out of a bootstrap. **Out-of-fold (OOF) predictions** predictions for each row from a model that did not train on it. **Outlier** extreme value. **Overfitting** fitting noise. **p-value** probability of data this extreme under H0. **Parameter** learned value. **Parquet** columnar file format. **PCA** principal component analysis. **Permutation importance** metric drop after shuffling a feature. **Pipeline** chained steps fitted on training data. **Precision** TP/(TP+FP). **Prevalence/base rate** share of positives. **PR-AUC** area under precision-recall curve. **Random forest** bagged randomised trees. **Random search** sampled hyper-parameter search. **Recall** TP/(TP+FN). **Regression** predicting numbers. **Regularisation** penalty reducing overfitting. **RFM** recency, frequency, monetary. **ROC-AUC** area under ROC curve. **ROW** Rest of World (non-UK). **SHAP** Shapley-based explanations. **Silhouette** cluster cohesion/separation score. **SMOTE** synthetic minority oversampling. **Sparse matrix** stores non-zeros only. **Specificity** TN/(TN+FP). **Standardisation** z-score scaling. **Stratification** preserving class proportions. **Supervised learning** learning from labelled data. **SVD** singular value decomposition. **Target** value to predict. **TF-IDF** term-frequency × inverse-document-frequency. **Train/validation/test** fit / select / final evaluation sets. **Type I/II error** false positive/negative decisions. **Underfitting** model too simple. **Unsupervised learning** no labels. **Variance** (model) sensitivity to training data; (statistical) spread. **Ward linkage** variance-minimising merge rule. **Winsorise** cap extreme values. **XGBoost** regularised gradient boosting. **z-score** (x−mean)/sd.

---

# 18. Exercises and study path

## 18.1 Map your repo to the course
| Notebook | Chapters |
|---|---|
| 01 EDA | 3, 4 |
| 02 Leakage audit | 5 |
| 03 Features | 6 |
| 04 Segmentation | 7, 12 |
| 05 Baselines/imbalance | 8, 9, 10 |
| 06 Tuning/final | 11, 12, 14 |
| 07 Interpretation | 13 |

## 18.2 Exercises
1. Re-derive accuracy, precision, recall, F1 for the hold-out confusion matrix (TN 3,395, FP 187, FN 176, TP 200) by hand.
2. Change the threshold from 0.61 to 0.4 in notebook 06; predict the direction of precision/recall change, then check.
3. Add a feature (e.g. share of lines priced above £15); does permutation importance rank it? Does PR-AUC improve beyond noise (use the paired bootstrap)?
4. Replace K-means by a Gaussian mixture in notebook 04 with k chosen by BIC; compare segments (ARI).
5. Add **CatBoost** and **Optuna** tuning; compare with random search at equal time.
6. Replace TF-IDF by sentence embeddings of product names; test on the temporal split.
7. Frame a **regression** task: predict order value from basket composition; choose metrics and baselines.
8. Build a **multi-class** model for the top 5 countries + other; use macro-F1.
9. Write a unit test that fails if any feature was computed using the label.
10. Deliberately create leakage (target-encode CustomerNo with no CV), watch the score jump, then fix it.
11. Create a cost matrix (missed ROW order costs £50, false alarm £5) and find the cost-minimising threshold.
12. Build an Azure version: ADLS → Delta (bronze/silver/gold) → Databricks notebooks → MLflow.

## 18.3 Study path
1. Python + pandas (data wrangling), 2. statistics & probability (distributions, CIs, tests), 3. linear algebra & calculus basics (vectors, matrices, gradients), 4. scikit-learn (pipelines, CV), 5. gradient boosting + tuning, 6. unsupervised learning, 7. model interpretation, 8. SQL and Spark, 9. MLOps (Git, CI, MLflow, containers), 10. one deep-learning course, 11. build portfolio projects with *honest* validation.

Recommended books: *An Introduction to Statistical Learning* (James et al.), *Hands-On Machine Learning with scikit-learn, Keras & TensorFlow* (Géron), *The Elements of Statistical Learning* (Hastie et al.), *Interpretable Machine Learning* (Molnar), *Feature Engineering for Machine Learning* (Zheng & Casari).

## 18.4 The three lessons of this project
1. **Validate like the real world.** Split the way deployment will split (new customers, future dates).
2. **Be suspicious of great results.** A 95 % that falls to chance under a stricter test was never real.
3. **Compare with a baseline and report uncertainty.** Honest, modest numbers beat impressive, wrong ones.
