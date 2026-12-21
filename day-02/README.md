# Day 02: K-Nearest Neighbors, Naive Bayes, and Support Vector Machines

Day 02 studies three fundamentally different classifiers.

| Algorithm | Core idea | Mathematical object it learns | Main sensitivity |
|---|---|---|---|
| K-Nearest Neighbors (KNN) | A query resembles nearby training observations | A neighborhood in feature space | Feature scales and choice of `k` |
| Gaussian Naive Bayes | Apply Bayes' theorem with a conditional-independence assumption | Prior probabilities and class-wise feature distributions | The independence assumption and variance estimates |
| Support Vector Machine (SVM) | Maximize the separation between classes | A maximum-margin boundary or support-vector expansion | Scaling, `C`, kernel, and `gamma` |

All three notebooks use scikit-learn, a stratified 80/20 split, and 5-fold stratified cross-validation. Stratification preserves the class proportions in both the split and every fold.

## Folder structure

```text
day-02/
|-- README.md
|-- knn.ipynb
|-- naive-bayes.ipynb
|-- svm.ipynb
`-- models/
    |-- knn_baseline.pkl
    |-- knn_tuned.pkl
    |-- naive_bayes_baseline.pkl
    |-- naive_bayes_tuned.pkl
    |-- svm_baseline.pkl
    `-- svm_tuned.pkl
```

Files ending in `.pkl` contain the fitted preprocessing and model steps. Load them with `joblib.load(...)`, not with Python's raw `pickle.load(...)`.

---

# 1. How classification differs from regression

Regression predicts a continuous number. Classification predicts a category.

For a binary classifier:

```text
class 0 = negative / benign
class 1 = positive / malignant
```

The notebook examples use:

- KNN: breast-cancer diagnosis,
- Naive Bayes: wine cultivar,
- SVM: breast-cancer diagnosis.

## Training, validation, and testing

The dataset is divided once into training and test sets:

```text
All labeled data
|-- Training set (80%)
`-- Test set (20%)
```

Cross-validation uses only the training set:

```text
Fold 1  Train | Fold 1 held out
Fold 2  Train | Fold 2 held out
...
Fold 5  Train | Fold 5 held out
```

For every candidate configuration, scikit-learn trains on four folds and validates on the remaining fold. It repeats this five times. The test set is not used to choose hyperparameters.

## Metrics used in these notebooks

| Metric | Formula | Meaning |
|---|---|---|
| Accuracy | `(TP + TN) / (TP + TN + FP + FN)` | Fraction of all predictions that are correct |
| Precision | `TP / (TP + FP)` | Of predicted positives, how many are truly positive |
| Recall | `TP / (TP + FN)` | Of actual positives, how many we find |
| F1 score | `2 * precision * recall / (precision + recall)` | Harmonic mean of precision and recall |
| Macro F1 | Mean F1 over classes | Gives every class equal weight |
| ROC-AUC | Area under the ROC curve | Ranking quality across classification thresholds |

Here, `TP`, `TN`, `FP`, and `FN` mean true positive, true negative, false positive, and false negative.

Accuracy alone can hide poor performance on a rare class. A macro metric or recall is often more informative in that case.

---

# 2. K-Nearest Neighbors

Notebook: [knn.ipynb](knn.ipynb)

## 2.1 Intuition

KNN makes a prediction by comparing a new observation with observations in the training set.

Suppose a patient has feature vector `x`:

```text
x = [mean radius, mean texture, mean area, ...]
```

The model:

1. computes the distance from `x` to every training observation,
2. keeps the `k` nearest observations,
3. returns the majority class for classification.

Example with `k = 5`:

```text
3 benign neighbors
2 malignant neighbors
prediction = benign
```

If the neighbors are weighted by distance, a close neighbor contributes more than a distant neighbor.

## 2.2 Mathematical meaning

For Minkowski distance:

```text
d(x, z) = (sum_j |x_j - z_j|^p)^(1/p)
```

- `p = 1`: Manhattan distance,
- `p = 2`: Euclidean distance.

Euclidean distance is:

```text
d(x, z) = sqrt((x1-z1)^2 + (x2-z2)^2 + ...)
```

The selected neighbor set is:

```text
N_k(x) = the k training observations with the smallest d(x, z)
```

For unweighted voting:

```text
score_c(x) = number of neighbors in class c
prediction(x) = argmax_c score_c(x)
```

For distance-weighted voting:

```text
score_c(x) = sum_{z in N_k(x), class(z)=c} 1/d(x,z)
```

## 2.3 Why scaling is essential

The breast-cancer dataset contains features with very different ranges.

```text
mean radius: approximately 6 to 28
mean area: approximately 143 to 2501
```

Without scaling, a squared area difference can dominate a radius difference simply because area has larger units. The notebook applies `StandardScaler` inside a pipeline:

```text
scaled_value = (value - training_mean) / training_standard_deviation
```

The `SimpleImputer` is included as an industry-standard safeguard. It would replace missing values with the training median if missing values were introduced later.

The complete pipeline is:

```text
raw features -> median imputer -> scaler -> KNN
```

The imputer and scaler are fitted during each cross-validation training fold, preventing test-fold preprocessing leakage.

## 2.4 Choosing `k`

- `k = 1`: very flexible and sensitive to noise; high variance.
- Large `k`: smoother and more stable; may ignore local structure and cause bias.
- An even `k` can produce ties in binary classification; odd values are often used.

The notebook searches odd values from 1 through 31. It also compares:

- uniform neighbors,
- distance-weighted neighbors,
- StandardScaler and MinMaxScaler,
- Manhattan and Euclidean distances.

The grid uses `f1_macro` for refitting, so the selected model is the one with the best mean validation macro-F1 score.

## 2.5 Reading the code

```python
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", KNeighborsClassifier())
])
```

This is a deployment-oriented unit: all preprocessing and the estimator are saved together. A single call to `predict()` applies median imputation, scaling, and distance-based classification in the correct order.

## 2.6 Example interpretation

The notebook compares KNN against `DummyClassifier(strategy="most_frequent")`. The dummy baseline always predicts the dominant class. KNN is useful only if it substantially improves over this baseline on validation data.

Cross-validation is particularly important for KNN because `k` controls model complexity. Selecting `k` by the test set would make the test accuracy optimistically biased.

---

# 3. Gaussian Naive Bayes

Notebook: [naive-bayes.ipynb](naive-bayes.ipynb)

## 3.1 Intuition

Naive Bayes predicts the class that is most probable after observing the features.

For features `x = (x1, x2, ..., xn)` and class `c`, Bayes' theorem gives:

```text
P(c | x) = P(x | c) * P(c) / P(x)
```

- `P(c)` is the **class prior**.
- `P(x | c)` is the **class-conditional likelihood**.
- `P(x)` is the evidence and is constant across classes for a given observation.
- `P(c | x)` is the posterior probability.

Prediction therefore becomes:

```text
prediction(x) = argmax_c P(c) * P(x | c)
```

## 3.2 The "naive" independence assumption

Naive Bayes assumes that features are conditionally independent given the class:

```text
P(x | c) = P(x1 | c) * P(x2 | c) * ... * P(xn | c)
```

Real features are often correlated. For example, radius and area can move together. The independence assumption is usually false, so the model is called "naive."

This assumption greatly simplifies estimation and may still work well in practice because the final class decision can remain correct even if individual probability estimates are imperfect.

## 3.3 Gaussian model for continuous features

The wine dataset contains continuous features such as alcohol and proline. `GaussianNB` models each feature within each class as a normal distribution:

```text
P(xj | c) = (1 / (sigma_cj * sqrt(2*pi))) *
            exp(-(xj-mu_cj)^2 / (2*sigma_cj^2))
```

For class `c` and feature `j`:

- `mu_cj` is the mean of feature `j` for class `c`,
- `sigma_cj^2` is the variance of feature `j` for class `c`.

For a new observation:

```text
log P(c | x) is proportional to
log P(c) + sum_j log P(xj | c)
```

The log form is used because multiplying many probabilities can create very small numbers and underflow.

## 3.4 Priors and variance smoothing

If priors are not supplied, scikit-learn estimates class priors from class frequencies:

```text
P(c) = number of training observations in c / number of training observations
```

`var_smoothing` adds a small amount to every feature variance:

```text
adjusted_variance = measured_variance + var_smoothing * overall_variance
```

It improves numerical stability and prevents extremely small variances from producing extreme probabilities.

The notebook tunes `var_smoothing` over 25 logarithmic values from `10^-12` to `1`.

## 3.5 Scaling and the notebook code

GaussianNB can be trained with or without `StandardScaler`. The grid tests both:

```python
param_grid = {
    "scaler": ["passthrough", StandardScaler()],
    "model__var_smoothing": np.logspace(-12, 0, 25)
}
```

Scaling preserves the shape of each normal distribution but changes its units and overall variance. Comparing both choices lets cross-validation decide whether scaling helps for this dataset.

The pipeline remains one deployable unit:

```text
raw wine features -> optional scaler -> GaussianNB
```

## 3.6 Where Naive Bayes is strong

Naive Bayes is often effective because it:

- trains quickly,
- handles high-dimensional data,
- has few parameters,
- works with small datasets,
- provides probabilistic predictions.

Its limitations are the independence assumption and potentially unreliable probability calibration.

---

# 4. Support Vector Machines

Notebook: [svm.ipynb](svm.ipynb)

## 4.1 Intuition

An SVM searches for the boundary that separates classes with the largest possible margin.

```text
class A   |   separating boundary   |   class B
```

Points closest to the boundary are **support vectors**. They determine or support the final decision boundary.

For a linear boundary:

```text
f(x) = w dot x + b
```

Prediction is:

```text
if f(x) >= 0: class 1
if f(x) < 0:  class 0
```

The margin is the distance from the boundary to the nearest training point.

## 4.2 Maximum-margin objective

For separable data, an SVM can maximize:

```text
2 / ||w||
```

Equivalently, it minimizes:

```text
(1/2) * ||w||^2
```

subject to each observation being on the correct side with sufficient margin:

```text
y_i * (w dot x_i + b) >= 1
```

The constraint says that:

- correctly classified points are on the correct side,
- they are at least one scaled margin unit away from the boundary.

## 4.3 Soft margin and `C`

Real data usually overlap. The soft-margin formulation allows violations:

```text
(1/2)||w||^2 + C * sum_i xi_i
```

- `xi_i` measures each point's margin violation,
- `C` controls the trade-off between a wide margin and training errors.

Interpretation:

- Small `C`: favor a wider, simpler margin; tolerate more violations.
- Large `C`: penalize violations heavily; fit training data more closely.

Large `C` can overfit; small `C` can underfit.

## 4.4 Kernels and nonlinear boundaries

If classes are not linearly separable, an SVM can map data into a richer feature space using a kernel.

A kernel is a similarity function:

```text
K(x, z) = phi(x) dot phi(z)
```

The notebook compares:

| Kernel | Boundary behavior |
|---|---|
| Linear | Straight hyperplane |
| RBF | Flexible local regions based on radial similarity |
| Polynomial | Curved boundary controlled by degree |

Common RBF form:

```text
K(x, z) = exp(-gamma * ||x-z||^2)
```

`gamma` controls influence:

- Small `gamma`: each support vector has broad influence and the boundary is smoother.
- Large `gamma`: influence becomes local and the boundary can become very irregular.

The grid tunes `C`, kernel, `gamma`, and polynomial degree.

## 4.5 Scaling and the pipeline

SVM optimization depends on distances and dot products. `StandardScaler` is essential because features such as area can dominate features such as smoothness.

The notebook uses:

```python
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC())
])
```

Scaling happens inside cross-validation so the scaler is fitted only on each training fold.

The tuned result is the `GridSearchCV.best_estimator_`, a pipeline containing both the fitted scaler and final SVM.

## 4.6 Reading the results

The notebook reports:

- training accuracy,
- test accuracy,
- precision,
- recall,
- F1-score,
- support for each class.

A small difference between training and test accuracy suggests stable generalization. A large difference may indicate overfitting.

For the breast-cancer target, malignant cases are the positive class in the classification report only if the report targets are interpreted consistently. The dataset target mapping is available as `data.target_names`.

---

# 5. Comparing the three algorithms

| Property | KNN | GaussianNB | SVM |
|---|---|---|---|
| Training cost | Mostly stores training data | Learns means, variances, and priors | Solves an optimization problem |
| Prediction cost | Compares with neighbors | Applies learned distributions | Uses support vectors |
| Handles nonlinear patterns | Yes, locally | Only through its distribution assumptions | Yes, with kernels |
| Sensitive to scaling | Very high | Moderate | High |
| Produces class probability | Counts or nearest-neighbor proportions | Direct probability model | Can use probability calibration |
| Main tuning choices | `k`, weights, distance | `var_smoothing`, priors | `C`, kernel, `gamma`, degree |

For small tabular datasets:

- KNN is an easy spatial baseline,
- Naive Bayes is fast and interpretable as a probabilistic baseline,
- SVM is a strong nonlinear or high-margin baseline.

No algorithm is universally best. The correct choice depends on data size, feature distributions, class balance, scaling, inference needs, and the cost of false predictions.

# 6. Loading a trained model

```python
import joblib

model = joblib.load("day-02/models/knn_tuned.pkl")

prediction = model.predict(new_dataframe)
probability = model.predict_proba(new_dataframe)
```

`new_dataframe` should contain the same feature names and in the same order as the training data.

# 7. Interview revision

Be ready to explain:

1. KNN: distances, neighbor voting, scaling, choice of `k`, lazy learning.
2. Naive Bayes: Bayes' theorem, priors, likelihoods, independence assumption, log probabilities.
3. SVM: hyperplane, margin, support vectors, soft margin, `C`, kernels, `gamma`.
4. Why preprocessing belongs inside a pipeline.
5. Why cross-validation must use training data only.
6. Why macro-F1 can be preferable to accuracy on imbalanced data.
