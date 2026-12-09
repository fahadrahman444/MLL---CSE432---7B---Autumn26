# Machine Learning (CSE432) — Complex Engineering Problem Solution

**Course:** Machine Learning (CSE432)  
**University:** University of Information Technology and Sciences (UITS)  
**Topic:** Customer Churn Prediction (Telecommunications)

---

## Part A (10 Marks)

### 1. Target Variable
* **`Churn`** (binary outcome: `Yes` or `No`).

### 2. Numerical and Categorical Attributes
* **Identifier (Non-predictive):** `Customer ID` (must be excluded from modeling).
* **Numerical Attributes (4):**
  * `Age` (discrete/continuous numeric)
  * `Monthly Bill ($)` (continuous numeric)
  * `Customer Support Calls` (discrete count)
  * `Tenure (Months)` (discrete numeric)
* **Categorical Attributes (4 input features + 1 target):**
  * **Nominal:** `Internet Type` (`Fiber`, `DSL`), `Payment Method` (`Credit Card`, `Bank Transfer`, `Mobile Banking`), `Streaming Service` (`Yes`, `No`).
  * **Ordinal:** `Contract Type` (`Monthly` < `Annual` < `Two-Year`, ordered by commitment duration).
  * **Target (Binary Categorical):** `Churn` (`Yes`, `No`).

### 3. Classification or Regression Problem?
* This is a **Binary Classification** problem.
* **Justification:** The target variable `Churn` takes two discrete, mutually exclusive categorical labels (`Yes` and `No`), rather than a continuous numerical quantity. The goal is to assign each customer to one of these two classes (or predict the probability of belonging to the `Yes` class).

### 4. Necessary Preprocessing Steps
1. **Drop Identifier:** Remove `Customer ID` so the model does not memorize arbitrary IDs.
2. **Encode Categorical Features:**
   * Encode `Churn` as binary (`Yes` $\to 1$, `No` $\to 0$).
   * Binary-encode 2-category features (`Internet Type`, `Streaming Service`).
   * **One-Hot Encode** nominal multi-class features (`Payment Method`) to avoid introducing artificial ordering.
   * **Ordinal Encode** (`Monthly = 0`, `Annual = 1`, `Two-Year = 2`) or One-Hot Encode `Contract Type`.
3. **Feature Scaling:** Apply Standardization (Z-score) or Min-Max Scaling to numerical features (`Age`, `Monthly Bill ($)`, `Customer Support Calls`, `Tenure (Months)`), which is essential for distance- and gradient-based models (k-NN, SVM, Logistic Regression, Neural Networks).
4. **Missing Value & Outlier Handling:** Although the 10-row sample has no missing values, production pipelines should include imputation (median for numerical, mode for categorical) and outlier checks.
5. **Validation Strategy:** With only $n = 10$ samples (5 `Yes`, 5 `No`), use **Stratified $k$-Fold Cross-Validation** (e.g., 5-fold) or **Leave-One-Out CV** instead of a single train/test split.

---

## Part B (25 Marks)

### 1. Linear Regression
* **Suitability:** **Unsuitable.**
* **Reason:** Linear Regression predicts unbounded continuous values $(-\infty, +\infty)$, whereas `Churn` is a binary categorical outcome.
* **Advantages:** Simple to implement, fast to compute, and coefficients are easy to interpret.
* **Limitations:** Predicted outputs can fall outside $[0, 1]$, it does not produce valid class probabilities, and it is sensitive to outliers and non-linear class boundaries.

### 2. Logistic Regression
* **Suitability:** **Suitable.**
* **Reason:** Specifically designed for binary classification, outputs calibrated churn probabilities, and works well on small datasets with clear linear trends (e.g., shorter tenure and more support calls correlate with higher churn).
* **Advantages:** Interpretable feature weights/odds ratios, low variance on small $n$, fast training, and probabilistic predictions.
* **Limitations:** Assumes a linear relationship between features and log-odds, requires feature scaling and categorical encoding, and can struggle with complex non-linear interactions.

### 3. Naive Bayes
* **Suitability:** **Suitable.**
* **Reason:** Performs reliably on very small datasets ($n = 10$) and handles mixed categorical/numerical attributes well.
* **Advantages:** Low data requirement, fast training and inference, naturally resistant to overfitting on small samples, and provides probabilistic outputs.
* **Limitations:** Assumes conditional independence among features—violated here because `Contract Type`, `Tenure`, and `Customer Support Calls` are correlated—and requires Laplace smoothing to avoid zero-probability issues on unseen categories.

### 4. Decision Tree
* **Suitability:** **Suitable.**
* **Reason:** Naturally handles mixed numerical and categorical data and captures clear threshold/rule-based patterns in this dataset (e.g., `Contract Type = Monthly` and `Tenure <= 15`).
* **Advantages:** Requires no feature scaling, produces transparent "if-then" rules easily understood by non-technical stakeholders, and models non-linear relationships.
* **Limitations:** High variance and prone to overfitting on $n = 10$ unless constrained (e.g., `max_depth`), and small changes in data can alter the tree structure.

### 5. k-Nearest Neighbors (k-NN)
* **Suitability:** **Moderately Suitable (with caution).**
* **Reason:** Works on balanced, small datasets, but mixed feature types and one-hot encoding expand dimensionality relative to $n = 10$, making distance metrics less reliable.
* **Advantages:** Non-parametric (makes no distributional assumptions), zero training time, and intuitive similarity-based logic.
* **Limitations:** Highly sensitive to feature scaling and irrelevant features, choice of $k$ is severely constrained when $n = 10$, and inference scales poorly as data grows.

### 6. Support Vector Machine (SVM)
* **Suitability:** **Moderately Suitable (with a Linear Kernel); Less Suitable with complex non-linear kernels.**
* **Reason:** Maximum-margin classification generalizes well on small, separable datasets, though non-linear kernels (e.g., RBF) risk overfitting on only 10 rows.
* **Advantages:** Effective in higher-dimensional spaces (after one-hot encoding) and robust to overfitting when properly regularized ($C$).
* **Limitations:** Requires scaling and encoding, lacks interpretability (black-box), does not output probabilities natively, and is sensitive to hyperparameter tuning.

### 7. Neural Networks
* **Suitability:** **Unsuitable.**
* **Reason:** Deep/multi-layer neural networks have far more parameters than the 10 available training samples, leading to severe overfitting.
* **Advantages:** Capable of learning complex non-linear patterns and automatic feature representations on massive datasets.
* **Limitations:** Requires large training data, acts as a black box (no explainability), is computationally expensive, and requires careful tuning and scaling.

### 8. Ensemble Learning (e.g., Random Forest, Gradient Boosting)
* **Suitability:** **Partially Suitable (Overkill for $n = 10$).**
* **Reason:** Random Forest reduces single-tree variance and handles tabular data well, but ensembles (especially boosting) are unnecessarily complex for 10 rows and lose single-tree interpretability.
* **Advantages:** High predictive accuracy, robust to non-linearities, and provides feature importance rankings.
* **Limitations:** Harder to explain individual predictions to managers than a single Decision Tree, and boosting can easily memorize/overfit a 10-row dataset.

---

## Part C (30 Marks)

### Three Most Appropriate Algorithms
1. **Decision Tree**
2. **Logistic Regression**
3. **Naive Bayes**

---

### 1. Decision Tree
* **Why it could perform well:** The dataset exhibits sharp, separable decision rules (for example, all `Monthly` contract customers with $\ge 4$ support calls and tenure $\le 15$ months churned, while `Annual`/`Two-Year` customers with $\le 2$ support calls did not). A shallow tree can capture this structure cleanly.
* **How dataset characteristics support this choice:**
  * Mixed data types (4 numerical, 4 categorical) are handled natively without normalization.
  * Balanced classes (5 `Yes`, 5 `No`) prevent biased majority-class splits.
* **Possible challenges:** Severe overfitting if tree depth is unrestricted on $n = 10$; high sensitivity to small data variations.

### 2. Logistic Regression
* **Why it could perform well:** With regularization (L2/Ridge), Logistic Regression has low variance, preventing overfitting on $n = 10$, while cleanly modeling monotonic trends (higher `Customer Support Calls` $\to$ higher churn; higher `Tenure` and `Monthly Bill` $\to$ lower churn).
* **How dataset characteristics support this choice:**
  * Binary target (`Churn`) matches logistic regression directly.
  * Balanced 50/50 class split avoids skewed decision thresholds.
  * Strong linear separability between churners and non-churners in the observed features.
* **Possible challenges:** Requires one-hot encoding (increasing feature count relative to $n = 10$) and feature scaling; correlated features (e.g., `Tenure` and `Contract Type`) can cause unstable weights without regularization.

### 3. Naive Bayes
* **Why it could perform well:** Generative probabilistic models estimate class-conditional distributions with very few parameters, making them effective when training samples are scarce ($n = 10$).
* **How dataset characteristics support this choice:**
  * Very small sample size ($n = 10$) favors low-variance models.
  * Balanced priors ($P(\text{Yes}) = P(\text{No}) = 0.5$) give unbiased baseline probabilities.
  * Distinct feature distributions between the two classes allow strong likelihood separation.
* **Possible challenges:** Feature independence assumption is violated (e.g., `Internet Type = DSL` and `Streaming Service = No` often co-occur); unseen category combinations in test data can cause zero-probability errors without smoothing.

---

## Part D (25 Marks)

### Recommended Algorithm: **Decision Tree** (shallow/pruned, e.g., `max_depth = 2` or `3`)

*(Note: Logistic Regression is a close second, but a pruned Decision Tree best satisfies non-technical manager comprehension alongside strong accuracy on this data.)*

### Justification Across Criteria
1. **Accuracy:** Captures the dominant churn drivers (`Contract Type`, `Tenure`, `Customer Support Calls`) with high accuracy while pruning (`max_depth`) prevents memorizing noise.
2. **Interpretability:** Produces explicit, human-readable **if-then rules** (e.g., *"If Contract Type is Monthly AND Support Calls $\ge 4$, predict Churn = Yes"*), directly explaining **why** a customer may leave.
3. **Computational Complexity:** Very low—training complexity is roughly $O(n \cdot d \log n)$ and prediction is $O(\text{depth})$, running instantaneously.
4. **Scalability:** Scales well to thousands of records (though for hundreds of thousands of noisy records, ensembles are preferred—see Part E).
5. **Business Usability:** Non-technical managers can visually inspect the tree diagram without mathematical background, immediately translating leaf rules into retention actions (e.g., offering annual contract discounts to monthly subscribers with frequent support calls).

---

## Part E (10 Marks)

### Would Your Recommendation Change?
**Yes.** A single Decision Tree would no longer be the best choice.

### Why a Single Decision Tree Falls Short Here
* **500,000 rows & 50+ features:** A single greedy tree becomes unstable and struggles to capture subtle interactions across ~58 features.
* **Noisy records:** Single trees easily overfit noisy data points, degrading generalization accuracy.
* **Missing values:** Standard single trees (e.g., basic CART) often require separate imputation preprocessing.

### Most Appropriate Algorithm: **Gradient Boosted Decision Trees (e.g., XGBoost / LightGBM) or Random Forest**

**Why Gradient Boosted Decision Trees (XGBoost / LightGBM) are ideal:**
1. **Scalability & Speed:** Built with histogram-based splitting and parallelization, handling 500,000+ rows and 50+ features efficiently.
2. **Missing Values:** Natively learns optimal default split directions for missing values without manual imputation.
3. **Noise Robustness:** Regularization (`max_depth`, `min_child_weight`, L1/L2 penalties, subsampling) prevents overfitting to noisy records, delivering state-of-the-art accuracy on large tabular datasets.
4. **Explainability:** While more complex than a single tree, global **feature importance** and **SHAP (SHapley Additive exPlanations)** values still clearly explain to managers *which* factors caused a specific customer's churn risk.
