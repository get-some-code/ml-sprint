# Day 01: Regression, Logistic Regression, Regularization, and Model Selection

This folder introduces the complete basic machine-learning workflow:

1. represent a real problem as a dataset,
2. understand which algorithm fits the target variable,
3. split and preprocess data,
4. train a model,
5. evaluate it on unseen data,
6. control overfitting,
7. tune hyperparameters,
8. choose a final model and validate it once.

The notebooks use scikit-learn datasets and NumPy implementations. The goal is not only to run code, but to understand what every code block does and how to revise it for an interview or a future project.

## Folder structure

```text
day-01/
|-- README.md
|-- linear-regression/
|   |-- lr-from-scratch.ipynb
|   `-- lr-using-sklearn.ipynb
|-- logistic-regression/
|   |-- lgr-from-scratch.ipynb
|   `-- lgr-using-sklearn.ipynb
|-- regularization/
|   `-- ridge-lasso-elasticnet.ipynb
`-- cross-validation-&-hyperparameter-tuning.ipynb/
    `-- cv-&-hpt.ipynb
```

The last section is currently stored inside a folder that has the same descriptive name as the topic.

## 0. Core concepts used throughout Day 01

### Features and targets

- A **feature**, `X`, is an input used for prediction.
- A **target**, `y`, is the value we want to predict.
- In linear regression, `y` is continuous, such as a diabetes score or test score.
- In logistic regression, `y` is categorical, such as malignant/benign or 0/1.

### Training, validation, and test sets

- The **training set** teaches the model.
- The **validation set** helps choose hyperparameters or compare models.
- The **test set** provides a final, unbiased estimate after model choices are complete.
- If cross-validation is used, validation is performed from repeated folds inside the training set.

The split performed in these notebooks is normally:

```text
Entire dataset
├── Training set: 80%
└── Test set: 20%
```

### Reproducibility

`random_state=42` controls randomness in data splitting and other randomized operations. It makes the result reproducible, but it does not guarantee that the model is universally correct.

### Why scaling matters

Many algorithms compare or combine feature values. If one feature ranges from 0 to 1 and another from 0 to 1,000,000, the large-valued feature can dominate. `StandardScaler` transforms each feature to a distribution with mean approximately zero and standard deviation approximately one:

```text
scaled_value = (value - training_mean) / training_standard_deviation
```

Important rule: call `fit_transform` only on training data. Call `transform` on test data. Fitting the scaler on test data leaks test-set information into training.

---

# 1. Linear regression

Notebook: [lr-from-scratch.ipynb](linear-regression/lr-from-scratch.ipynb)

## 1.1 What linear regression predicts

Linear regression predicts a continuous number. For one feature:

```text
prediction = w * x + b
```

- `w` is the **weight** or slope.
- `b` is the **bias** or intercept.
- `w` tells us how much the prediction changes when `x` increases by one unit.
- `b` is the predicted value when `x` is zero.

For several features:

```text
prediction = w1*x1 + w2*x2 + ... + wn*xn + b
```

## 1.2 Dataset in the scratch notebook

The scratch example predicts marks from hours studied:

| `X`: Hours studied | `y`: Marks |
|---:|---:|
| 1 | 20 |
| 2 | 30 |
| 3 | 40 |
| 4 | 50 |
| 5 | 60 |

The pattern is exactly linear. The line should learn approximately:

```text
marks = 10 * hours + 10
```

## 1.3 Mean squared error

The notebook minimizes:

```text
Loss = mean((prediction - actual)^2)
```

Squaring has two effects:

- positive and negative errors do not cancel,
- large mistakes receive a much larger penalty.

The notebook calculates gradients for gradient descent:

```text
dw = (2/n) * sum(X * (prediction - y))
db = (2/n) * sum(prediction - y)
```

The parameter update is:

```text
w = w - learning_rate * dw
b = b - learning_rate * db
```

## 1.4 Reading gradient descent

- The gradient points in the direction of steepest increase.
- Subtracting the gradient moves toward lower loss.
- `learning_rate` controls step size.
- Too small: training is slow.
- Too large: updates may jump over the minimum or diverge.
- `epochs` is the number of full update passes.

The notebook prints loss every 100 epochs. A decreasing loss indicates learning. The final `w` and `b` are used by `predict(x)`.

## 1.5 How to revise from scratch

Be able to explain these steps in order:

1. Initialize weight and bias.
2. Generate predictions.
3. Calculate mean squared error.
4. Calculate gradients.
5. Update parameters.
6. Repeat for a chosen number of epochs.
7. Use the learned parameters for prediction.

---

# 2. Linear regression with scikit-learn

Notebook: [lr-using-sklearn.ipynb](linear-regression/lr-using-sklearn.ipynb)

## 2.1 Dataset

The notebook loads `load_diabetes(as_frame=True)`.

- 442 patient observations
- 10 numeric features
- continuous target variable
- no missing values
- features are already standardized in this scikit-learn dataset

The features include age, sex, BMI, blood pressure, and six blood-serum measurements.

The `X` table contains inputs. The `y` series contains target values.

## 2.2 Data exploration

The notebook demonstrates:

- `X.head()` — preview rows,
- `X.shape` — number of rows and columns,
- `X.info()` — types and null status,
- `X.describe()` — summary statistics,
- `X.isnull().sum()` — missing values per column,
- a correlation heatmap — relationships between variables.

Correlation helps with intuition, but correlation alone does not prove causation and can miss nonlinear relationships.

## 2.3 Train-test split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

This creates a random 80/20 split. The model learns only from `X_train` and `y_train`.

## 2.4 Model training

```python
model = LinearRegression()
model.fit(X_train, y_train)
```

`LinearRegression` learns the coefficients and intercept by minimizing squared error. In contrast with the scratch notebook, scikit-learn performs the optimization internally.

## 2.5 Coefficients and intercept

`model.coef_` contains one coefficient per feature.

Example interpretation:

```text
coefficient for bmi = positive
```

For a one-unit change in standardized BMI, while all other features stay constant, the model's predicted target changes by that coefficient.

`model.intercept_` is the value predicted when all feature values are zero in the model's coordinate system.

## 2.6 Regression metrics

### MAE: mean absolute error

```text
MAE = mean(abs(actual - predicted))
```

It is easy to interpret in the target's units and is not strongly affected by outliers as MSE is.

### MSE: mean squared error

```text
MSE = mean((actual - predicted)^2)
```

It penalizes large errors heavily.

### RMSE: root mean squared error

```text
RMSE = sqrt(MSE)
```

RMSE has the same units as the target. It is usually easier to communicate than MSE.

### R-squared

```text
R2 = 1 - (sum of squared residuals / sum of squared baseline deviations)
```

Interpretation:

- 1.0: perfect prediction
- 0.0: no better than always predicting the mean
- negative: worse than the mean baseline

The notebook reports approximately 45.3% of test-target variation explained. This is a model-quality observation, not a proof that the model is suitable for clinical use.

## 2.7 Residual analysis

A residual is:

```text
residual = actual - predicted
```

A good residual plot should show no obvious curve or pattern:

- random scatter around zero is desirable,
- a U-shaped pattern suggests missed nonlinear structure,
- wider spread on one side suggests changing error variance,
- large isolated residuals identify possible outliers.

The actual-versus-predicted plot also uses a red diagonal line representing perfect predictions.

---

# 3. Logistic regression

Notebook: [lgr-from-scratch.ipynb](logistic-regression/lgr-from-scratch.ipynb)

## 3.1 Why not ordinary linear regression?

Linear regression can output any number. Classification needs a probability between 0 and 1, followed by a class decision.

Logistic regression:

1. computes a linear score `z`,
2. passes `z` through the sigmoid function,
3. interprets the result as a probability,
4. compares the probability with a threshold.

## 3.2 Sigmoid

```text
probability = 1 / (1 + exp(-z))
```

The sigmoid maps:

- very negative `z` to approximately 0,
- `z = 0` to 0.5,
- very positive `z` to approximately 1.

The code clips `z` to `[-500, 500]` to avoid extreme exponent overflow.

## 3.3 Binary prediction

The notebook uses:

```python
probability >= threshold
```

With threshold 0.5:

- probability less than 0.5 -> class 0,
- probability greater than or equal to 0.5 -> class 1.

The threshold is adjustable. Lowering it predicts positive more often, while raising it predicts positive more conservatively.

## 3.4 Log loss

The cost function is binary cross-entropy:

```text
loss = -mean(y*log(probability) + (1-y)*log(1-probability))
```

Why it is appropriate:

- a correct confident prediction receives a low penalty,
- a wrong confident prediction receives a large penalty,
- a probability near 0 or 1 is handled by clipping.

The epsilon used in the scratch implementation prevents `log(0)`.

## 3.5 Gradient derivation for implementation

For `m` examples:

```text
dw = X.T @ (probability - y) / m
db = sum(probability - y) / m
```

Parameters are updated using the same gradient-descent idea as linear regression:

```text
w = w - learning_rate * dw
b = b - learning_rate * db
```

## 3.6 Dataset and scaling

The scratch notebook uses the breast-cancer dataset:

- 569 observations
- 30 numeric features
- two classes: malignant and benign
- `target_names` is available from scikit-learn

The train-test split uses:

```python
stratify=y
```

Stratification preserves approximately equal class proportions in both sets.

The notebook standardizes training and test features using `StandardScaler`.

## 3.7 Scratch functions

| Function | Responsibility |
|---|---|
| `initialise_params` | Create zero weights and a zero bias |
| `sigmoid` | Convert a score to a probability |
| `predict_probability` | Compute `X @ w + b`, then sigmoid |
| `calculate_cost` | Compute binary log loss |
| `calculate_gradients` | Compute weight and bias gradients |
| `fit` | Initialize and train parameters |
| `predict` | Convert probabilities into class labels |

With 30 features and 5000 epochs, the implementation may converge to the correct decision boundary. Final weights and bias are learned values, not predefined constants.

---

# 4. Logistic regression with scikit-learn

Notebook: [lgr-using-sklearn.ipynb](logistic-regression/lgr-using-sklearn.ipynb)

The scikit-learn notebook follows the same pipeline but delegates optimization to `LogisticRegression`.

```python
model = LogisticRegression()
model.fit(X_train_scaled, y_train)
```

After training:

- `model.coef_` contains feature weights,
- `model.intercept_` contains the bias,
- `model.n_iter_` shows iterations used,
- `model.predict()` returns class labels,
- `model.predict_proba()` returns probabilities.

For binary classification, scikit-learn's probability array has two columns:

```text
column 0: probability of malignant
column 1: probability of benign
```

The target mapping is provided by scikit-learn and can be verified using `data.target_names`.

## 4.1 Classification metrics

The confusion matrix is arranged as:

```text
                 Predicted 0    Predicted 1
Actual 0              TN            FP
Actual 1              FN            TP
```

- **True Negative (TN):** correctly predicted negative.
- **False Positive (FP):** incorrectly predicted positive.
- **False Negative (FN):** incorrectly predicted negative.
- **True Positive (TP):** correctly predicted positive.

### Accuracy

```text
accuracy = (TP + TN) / (TP + TN + FP + FN)
```

Accuracy is not enough when classes are imbalanced.

### Precision

```text
precision = TP / (TP + FP)
```

How many predicted positives were really positive?

### Recall

```text
recall = TP / (TP + FN)
```

How many real positives did the model detect?

### F1 score

```text
F1 = 2 * precision * recall / (precision + recall)
```

F1 balances precision and recall.

### Log loss

The scikit-learn notebook uses `log_loss(y_test, y_prob)`. Unlike accuracy, log loss also rewards calibrated, confident correct probabilities and penalizes confident wrong probabilities.

---

# 5. Regularization

Notebook: [ridge-lasso-elasticnet.ipynb](regularization/ridge-lasso-elasticnet.ipynb)

## 5.1 The overfitting problem

A model with too much flexibility may memorize training noise. Training performance may look excellent while test performance is poor.

Regularization adds a penalty to the loss function. It discourages coefficients from becoming unnecessarily large.

```text
total loss = prediction error + regularization penalty
```

Scaling is important because coefficient size depends on feature units. The notebook uses `StandardScaler` before Ridge, Lasso, and Elastic Net.

## 5.2 Ridge regression: L2

```text
penalty = alpha * sum(weight^2)
```

Properties:

- shrinks coefficients,
- generally keeps all features,
- handles correlated features more smoothly,
- cannot normally set coefficients exactly to zero.

Use Ridge when many features are likely useful.

## 5.3 Lasso regression: L1

```text
penalty = alpha * sum(abs(weight))
```

Properties:

- shrinks coefficients,
- can set coefficients exactly to zero,
- performs automatic feature selection,
- may keep only one feature from a correlated group.

Use Lasso when a sparse model is useful.

## 5.4 Elastic Net

Elastic Net combines L1 and L2 penalties:

```text
penalty = alpha * (l1_ratio * sum(abs(weight))
                   + (1-l1_ratio) * sum(weight^2))
```

- `alpha` controls overall penalty strength.
- `l1_ratio` controls the L1/L2 balance.
- `l1_ratio = 0` is Ridge-like.
- `l1_ratio = 1` is Lasso-like.
- values between 0 and 1 mix both behaviors.

Use Elastic Net when many correlated features may exist and feature selection is useful.

## 5.5 Alpha in plain English

`alpha` is not learned by ordinary model fitting. It is a hyperparameter.

- `alpha = 0`: no regularization.
- small alpha: weak penalty.
- large alpha: stronger shrinkage.
- extremely large alpha: coefficients may become close to or exactly zero, which can underfit.

## 5.6 Notebook comparison

The notebook:

1. loads diabetes data,
2. splits into 80% training and 20% test data,
3. scales features,
4. trains Ridge with `alpha=0.1`,
5. trains Lasso with `alpha=0.1`,
6. trains Elastic Net with `alpha=0.1` and `l1_ratio=0.5`,
7. compares MAE, MSE, RMSE, and R-squared,
8. plots coefficient values,
9. counts coefficients exactly equal to zero.

The coefficient DataFrame makes the difference visible. Ridge may keep all coefficients nonzero, Lasso may eliminate features, and Elastic Net balances the two behaviors.

The markdown inference in the notebook says all features are used, but the actual number of zero coefficients should be computed from the selected model state and can depend on the environment or parameters.

---

# 6. Cross-validation and hyperparameter tuning

Notebook: [cv-&-hpt.ipynb](cross-validation-&-hyperparameter-tuning.ipynb/cv-&-hpt.ipynb)

## 6.1 Why use cross-validation?

A single train-test split can be lucky or unlucky. Cross-validation repeats the training/validation process using several partitions.

The notebook uses 5-fold shuffled `KFold`:

```text
Training data
├── Fold 1 used for validation
├── Fold 2 used for validation
├── Fold 3 used for validation
├── Fold 4 used for validation
└── Fold 5 used for validation
```

Every fold is used as validation once and training in the remaining folds.

## 6.2 Fold metrics

`cross_val_score` reports five R-squared values. Revision questions:

- **Mean:** average expected performance.
- **Standard deviation:** stability across folds.
- A low mean is weak performance.
- A high mean with high variation is unreliable.
- A slightly lower mean with low variation may be preferable.

## 6.3 Pipeline prevents leakage

The notebook places scaling and the model into a `Pipeline`:

```python
Pipeline([
    ("scalar", StandardScaler()),
    ("model", Ridge(alpha=0.1))
])
```

During each fold:

1. the scaler fits only on that fold's training portion,
2. training and validation portions are transformed,
3. the model trains,
4. validation score is calculated.

This prevents data from the validation fold leaking into scaling.

## 6.4 `cross_validate` versus `cross_val_score`

- `cross_val_score`: evaluates one metric.
- `cross_validate`: evaluates multiple metrics and optionally training scores.

The notebook uses:

- R2,
- negative mean absolute error,
- negative mean squared error,
- negative root mean squared error.

Scikit-learn uses negative values for loss metrics because cross-validation assumes higher scores are better. Prefix the mean with `-` to convert it back to MAE or RMSE.

## 6.5 GridSearchCV

Grid search tests every combination in a parameter grid.

Example:

```text
12 Ridge alpha values
x 5 folds
= 60 model fits
```

The notebook also grids Lasso and Elastic Net:

| Model | Tuned parameters |
|---|---|
| Ridge | `model__alpha` |
| Lasso | `model__alpha` |
| Elastic Net | `model__alpha`, `model__l1_ratio` |

The names begin with `model__` because the pipeline exposes parameters inside the named `"model"` pipeline step.

After grid search:

- `best_params_` is the best combination,
- `best_score_` is its mean cross-validation score,
- `best_estimator_` is the fitted model corresponding to that combination.
- `cv_results_` contains the complete score table.

## 6.6 RandomizedSearchCV

Randomized search chooses a fixed number of combinations from a distribution:

```python
n_iter=30
```

It is useful when the search space is large.

The notebook samples:

- `alpha` with `loguniform(0.001, 100)`,
- `l1_ratio` with `uniform(0.1, 0.9)`.

Log-uniform sampling is useful for alpha because values span several orders of magnitude. Uniform sampling gives each interval width equal probability, subject to the defined range.

Randomized search does not guarantee that the same result as grid search will be found, especially if grid search only considered specific values.

## 6.7 Grid search versus random search

| Situation | Recommended search |
|---|---|
| Few important parameters and manageable combinations | Grid search |
| Large or continuous search space | Random search |
| Unlimited computation | Grid search may still be more exhaustive |
| Limited computation | Random search |
| Need exact listed values | Grid search |

## 6.8 Final model selection workflow

The notebook compares:

1. cross-validation score before tuning,
2. best cross-validation score after grid or random search,
3. final test R-squared for each selected model.

Do not use test R-squared to tune the model repeatedly. Each test result after repeated testing becomes less independent.

The notebook writes:

```text
Select Lasso for GridSearchCV
```

Treat this as a result for the executed dataset and parameters. Re-run the notebook and verify with the newly generated scores rather than memorizing one leaderboard.

---

# 7. Evaluation summary

## Regression

Use:

- MAE for a direct average error,
- MSE for strong large-error penalty,
- RMSE for error in target units,
- R-squared for explained variation.

Always inspect residuals rather than relying only on one number.

## Classification

Use:

- accuracy for balanced classes and equal costs,
- precision for false-positive cost,
- recall for false-negative cost,
- F1 for balancing precision and recall,
- log loss for probability quality,
- confusion matrix to see the exact error types.

## Choosing a model

Use this short sequence:

```text
Question
  ├── Continuous target -> regression
  └── Class target -> classification

Regression
  ├── Few correlated features -> Ridge
  ├── Feature selection desired -> Lasso
  └── Correlation and sparsity both matter -> Elastic Net

Validation
  └── K-fold cross-validation + pipeline

Tuning
  ├── Small exhaustive grid -> GridSearchCV
  └── Large search space -> RandomizedSearchCV

Final check
  └── Held-out test set once
```

---

# 8. Environment and setup

The repository includes a Python virtual environment at `venv/`, but Jupyter should use the environment that contains the required packages.

Typical packages used:

```text
numpy
pandas
matplotlib
seaborn
scikit-learn
scipy
jupyter
```

On Windows, activate the repository environment:

```powershell
.\venv\Scripts\Activate.ps1
python -m pip install jupyter numpy pandas matplotlib seaborn scikit-learn scipy
python -m jupyter notebook
```

If a notebook kernel does not start, select the kernel associated with `venv` in Jupyter or VS Code.

Some linear-logistic notebook cells rely on imported utilities from earlier cells. Restart and run all cells from the beginning if a name such as `np`, `pd`, `plt`, or `sns` is reported as undefined.

---

# 9. Recommended revision order

1. Read linear-regression scratch code and explain gradient descent.
2. Read scikit-learn linear regression and explain each metric.
3. Read logistic-regression scratch code and explain sigmoid and log loss.
4. Read scikit-learn logistic regression and explain the confusion matrix.
5. Study Ridge, Lasso, and Elastic Net penalties.
6. Study pipelines and K-fold validation.
7. Explain GridSearchCV and RandomizedSearchCV.
8. Cover all notebooks and answer the interview questions below.

# 10. Interview-style revision questions

### Linear regression

1. What is the difference between weight and bias?
2. Why are squared errors used?
3. What happens if the learning rate is too large?
4. How is an epoch different from an iteration?
5. When should MAE be preferred over RMSE?
6. How do you interpret R-squared?
7. What should a residual plot look like?

### Logistic regression

1. Why is sigmoid necessary?
2. How is threshold 0.5 converted into a class?
3. Why is binary cross-entropy used instead of squared error?
4. What is stratification?
5. How do precision and recall differ?
6. Why can accuracy fail on imbalanced data?
7. What does log loss measure?

### Regularization

1. What does Ridge do to coefficients?
2. What does Lasso do to coefficients?
3. How does Elastic Net combine penalties?
4. Why is scaling important before regularization?
5. What is alpha?
6. What is `l1_ratio`?
7. How can regularization reduce overfitting?

### Cross-validation and tuning

1. What is K-fold cross-validation?
2. Why use a pipeline?
3. What is the difference between parameter and hyperparameter?
4. How does GridSearchCV work?
5. How does RandomizedSearchCV differ?
6. Why do negative MAE and MSE appear in cross-validation?
7. When should the test set be used?
8. Why should test data not tune hyperparameters repeatedly?
