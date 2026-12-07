Day 11 — Overfitting, Underfitting, Bias, Variance & Regularization
Goal: Understand why a model can perform well on training data but poorly on new data, learn how to diagnose this, and practise ways to improve generalization.

This guide covers every topic from Day 11 with plain-language explanations, examples, Python code, exercises, and a suggested workflow.
1. What does it mean for a model to generalize?
A machine learning model learns patterns from a training set. We want it to make good predictions on examples it has never seen.
- Training data: examples used to fit the model.
- Validation data: examples used to compare models and tune settings.
- Test data: a final, held-back set used to estimate performance after model choices are made.
- Generalization: how well the model performs on new, unseen examples.
Think of learning for an exam: memorizing the practice questions may help with those exact questions, but understanding the subject helps with new questions.
2. Overfitting
Overfitting occurs when a model learns the training examples too closely, including noise or accidental details.

Typical signs:
- Training error is very low.
- Validation/test error is noticeably higher.
- The model is sensitive to small changes in the training data.
Example
Imagine fitting a very wiggly curve through every point in a noisy dataset. It may pass close to all training points, but its predictions for new points can be poor.
Ways to reduce overfitting
- Collect more representative training data.
- Reduce model complexity.
- Use regularization.
- Use cross-validation to choose model settings.
- Prune decision trees or limit their depth.
- Use early stopping or dropout where appropriate for neural networks.
3. Underfitting
Underfitting occurs when a model is too simple, or has not learned enough, to capture the real patterns.

Typical signs:
- Training error is high.
- Validation/test error is also high.
- The model misses important relationships.
Example
If the true relationship between house size and price is curved but we force a straight line to represent it, the model may be too simple.
Ways to reduce underfitting
- Try a more expressive model.
- Add useful features.
- Reduce excessive regularization.
- Train longer when insufficient training is the issue.
- Check that the input data and features contain useful information.
4. Overfitting vs underfitting
Observation	Likely diagnosis
Low training error, much higher validation error	Overfitting
High training error, high validation error	Underfitting
Low and similar training and validation error	Good fit / useful generalization


These are useful clues, not absolute laws. Also consider data quality, distribution shift, and whether the validation set represents the real task.
5. Bias
Bias is error caused by a model's assumptions being too restrictive.

A high-bias model is often too simple to learn the true pattern. This commonly leads to underfitting.

Example: trying to describe a strongly curved relationship using only a straight line.
6. Variance
Variance describes how much a model's learned predictions would change if it were trained on a different sample of data.

A high-variance model is very sensitive to the particular training examples. This commonly leads to overfitting.

For a random variable, variance is the expected squared distance from its mean:
\[
\operatorname{Var}(X)=\mathbb{E}[(X-\mathbb{E}[X])^2]
\]
In machine learning, the bias–variance discussion is about the sources of prediction error and model sensitivity. It is not simply the same thing as calculating the variance of a column in a dataset.
7. Bias–variance tradeoff
As model flexibility increases:
- Bias often decreases because the model can represent more patterns.
- Variance can increase because the model can react more strongly to individual training examples.
The goal is not to make bias or variance individually zero. The goal is to find a model that performs well on unseen data.
Model behaviour	Bias	Variance
Underfitting	Often high	Often low
Useful fit	Balanced	Balanced
Overfitting	Often low	Often high


8. Regularization
Regularization adds a penalty to a model's training objective. The penalty discourages overly large coefficients, which can help reduce overfitting.

The regularization strength is controlled by a parameter. In scikit-learn's Lasso and Ridge, this parameter is named alpha.
- Smaller alpha: weaker penalty.
- Larger alpha: stronger penalty.
- Excessively large alpha: the model may become too constrained and underfit.
Regularization is not a guarantee of better results. We compare settings using validation or cross-validation.
9. Lasso regression — L1 regularization
Lasso adds a penalty based on the absolute values of coefficients:
\[
\text{Objective}=\text{RSS}+\alpha\sum_j|w_j|
\]
where w_j is a model coefficient and alpha controls penalty strength.

Key points:
- Shrinks coefficients toward zero.
- Can make some coefficients exactly zero.
- Can therefore perform feature selection.
- Can be useful when only a smaller subset of features is expected to be important.
Small example
Suppose a house-price model uses area, number of bedrooms, garden size, and distance to a station. If garden size adds little predictive value after accounting for the other variables, Lasso may shrink its coefficient to zero.

A zero coefficient means the fitted Lasso model does not use that feature in its linear prediction. It does not prove that the feature is universally unimportant.
10. Ridge regression — L2 regularization
Ridge adds a penalty based on the squares of coefficients:
\[
\text{Objective}=\text{RSS}+\alpha\sum_jw_j^2
\]
Key points:
- Shrinks coefficients toward zero.
- Usually does not make coefficients exactly zero.
- Often works well when many features contribute a little.
- Can be helpful when predictors are correlated.
Small example
If several measurements each provide some useful information about house prices, Ridge can reduce extreme coefficients while retaining all predictors in the model.
11. Lasso vs Ridge
Property	Lasso	Ridge
Penalty	L1: absolute coefficients	L2: squared coefficients
Shrinks coefficients	Yes	Yes
Can set coefficients to zero	Yes	Usually no
Feature selection	Can do this	Not usually
Useful starting point	Suspect only some features matter	Many features may contribute, especially correlated ones


Memory trick: Lasso can remove features from the fitted linear model; Ridge generally shrinks their weights.
12. Why do we scale features?
Lasso and Ridge penalize coefficient sizes. If one input feature is measured in dollars and another in kilometres, their numeric scales may be very different. Without scaling, the penalty can affect them unevenly.

Use StandardScaler inside a scikit-learn Pipeline. This ensures the scaler is fitted on training data only, helping prevent data leakage.
Practical: Run and understand the code
The example below creates a synthetic regression dataset. It then compares:
1. Linear Regression (no regularization)
2. Ridge (L2)
3. Lasso (L1)
Step 1 — Install the packages
python -m pip install numpy pandas scikit-learn matplotlib
Step 2 — Create a Python file
Create day11_practice.py and paste this code:
import numpy as np
import pandas as pd

from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score


# 1. Create a reproducible example dataset.
# There are 20 input features, but only 8 are informative.
X, y = make_regression(
    n_samples=600,
    n_features=20,
    n_informative=8,
    noise=25,
    random_state=42
)

# 2. Split the data.
# The test set is held back until final evaluation.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

# 3. Define three models.
# Scaling is fitted only on training data because it is inside each Pipeline.
models = {
    "Linear Regression": LinearRegression(),

    "Ridge (L2)": make_pipeline(
        StandardScaler(),
        Ridge(alpha=1.0)
    ),

    "Lasso (L1)": make_pipeline(
        StandardScaler(),
        Lasso(alpha=1.0, max_iter=20000)
    )
}

# 4. Train and evaluate each model.
results = []

for name, model in models.items():
    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    train_rmse = np.sqrt(
        mean_squared_error(y_train, train_predictions)
    )
    test_rmse = np.sqrt(
        mean_squared_error(y_test, test_predictions)
    )
    test_r2 = r2_score(y_test, test_predictions)

    # Get the final estimator from a Pipeline, if present.
    estimator = model[-1] if hasattr(model, "steps") else model
    coefficients = np.ravel(estimator.coef_)
    non_zero = np.count_nonzero(np.abs(coefficients) > 1e-8)

    results.append({
        "Model": name,
        "Train RMSE": round(train_rmse, 2),
        "Test RMSE": round(test_rmse, 2),
        "Test R2": round(test_r2, 3),
        "Non-zero coefficients": f"{non_zero}/{len(coefficients)}"
    })

    print(f"\n{name}")
    print(f"Training RMSE: {train_rmse:.2f}")
    print(f"Test RMSE:     {test_rmse:.2f}")
    print(f"Test R2:       {test_r2:.3f}")
    print(f"Non-zero coefficients: {non_zero}/{len(coefficients)}")

print("\nMODEL COMPARISON")
print(pd.DataFrame(results).to_string(index=False))
Step 3 — Run it
python day11_practice.py
Step 4 — Understand the output
- RMSE: Root Mean Squared Error. Lower is better when comparing models on the same target and dataset.
- R²: A measure of how much target variation the model explains relative to predicting the target mean. Higher is generally better; it can be negative on test data.
- Non-zero coefficients: How many feature weights are not approximately zero.
Do not expect one model to win every dataset. The purpose is to compare how the models behave.
Experiments — Change one thing at a time
Experiment A: Try different Ridge alpha values
Replace the Ridge model with each value below, run the script, and record the results:
Ridge(alpha=0.01)
Ridge(alpha=1.0)
Ridge(alpha=100.0)
Questions:
1. Do coefficient magnitudes generally shrink as alpha increases?
2. Does training error change?
3. Which alpha gives the best validation performance?
Experiment B: Try different Lasso alpha values
Lasso(alpha=0.01, max_iter=20000)
Lasso(alpha=1.0, max_iter=20000)
Lasso(alpha=10.0, max_iter=20000)
Questions:
1. How many coefficients are non-zero for each alpha?
2. Does Lasso remove more coefficients as alpha increases?
3. Can too much regularization hurt performance?
Experiment C: Observe underfitting and overfitting with polynomial models
This example compares polynomial models of different complexity. The data follows a smooth curve with noise. A high-degree polynomial can fit the training sample very closely but may generalize poorly.
import numpy as np
import matplotlib.pyplot as plt

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)

X = np.linspace(-3, 3, 80).reshape(-1, 1)
y = 0.5 * X[:, 0]**2 + np.sin(2 * X[:, 0]) + rng.normal(0, 1.2, 80)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

degrees = [1, 2, 5, 15]

for degree in degrees:
    model = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        LinearRegression()
    )
    model.fit(X_train, y_train)

    train_rmse = np.sqrt(
        mean_squared_error(y_train, model.predict(X_train))
    )
    test_rmse = np.sqrt(
        mean_squared_error(y_test, model.predict(X_test))
    )

    print(
        f"Degree {degree:2d} | "
        f"Train RMSE: {train_rmse:.2f} | "
        f"Test RMSE: {test_rmse:.2f}"
    )

    x_plot = np.linspace(-3, 3, 300).reshape(-1, 1)
    plt.plot(x_plot, model.predict(x_plot), label=f"Degree {degree}")

plt.scatter(X_train, y_train, label="Training points")
plt.scatter(X_test, y_test, marker="x", label="Test points")
plt.xlabel("X")
plt.ylabel("y")
plt.title("Model complexity: underfitting and overfitting")
plt.legend()
plt.show()
Interpretation:
- Degree 1 may be too simple and underfit.
- A moderate degree may capture the pattern better.
- A very high degree may fit noise and overfit.
The exact result depends on the generated sample. Use the printed train/test RMSE values to support your conclusion.
Practice tasks
Try these before checking the solutions.
Concept questions
1. Explain overfitting in your own words.
2. Explain underfitting in your own words.
3. What training/test error pattern suggests overfitting?
4. What error pattern suggests underfitting?
5. What is high bias?
6. What is high variance?
7. What is regularization?
8. What may happen if regularization is too strong?
9. What is the difference between Lasso and Ridge?
10. Why is feature scaling important for Lasso and Ridge?
Coding tasks
11. Run the main example and compare all three models.
12. Try Ridge alpha values 0.01, 1, and 100.
13. Try Lasso alpha values 0.01, 1, and 10.
14. Record the number of non-zero coefficients for each Lasso run.
15. Run the polynomial example and identify which degree appears to underfit and which appears to overfit.
Reflection
16. Write 4–5 sentences answering: “How can I tell whether my model is underfitting, overfitting, or generalizing well?”
Important good practices
- Never fit a scaler on the entire dataset before splitting; that leaks information from the test set.
- Keep the test set separate while choosing model settings.
- Use cross-validation on the training data to tune alpha.
- Compare models using the same data split and metric.
- Scale features before applying Lasso or Ridge in most ordinary use cases.
- A feature with a zero Lasso coefficient is not necessarily useless in every model or dataset.
- Do not assume regularization always improves results; measure performance.
What to learn next
Day 12 — Cross-Validation

Suggested topics:
- Train/validation/test split
- K-Fold Cross-Validation
- Stratified K-Fold
- Hyperparameter tuning
- Why cross-validation helps estimate generalization
