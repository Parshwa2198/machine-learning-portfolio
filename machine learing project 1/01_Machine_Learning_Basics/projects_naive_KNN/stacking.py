import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

X, y = make_classification(n_samples=2000, n_features=20, n_informative=5, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

base_models = [
    LogisticRegression(max_iter=1000),
    SVC(probability=True, random_state=42),
    DecisionTreeClassifier(max_depth=3, random_state=42),
]

# Steps 1-3: out-of-fold predictions become the meta table
meta_train = np.column_stack([
    cross_val_predict(m, X_train, y_train, cv=5, method="predict_proba")[:, 1]
    for m in base_models
])
print("Meta table shape:", meta_train.shape)   # (1400, 3): one column per model

# Step 4: train the meta model
meta = LogisticRegression().fit(meta_train, y_train)
print("Trust weights (LR, SVM, Tree):", meta.coef_)

# Step 5: re-train base models on the full training set
for m in base_models:
    m.fit(X_train, y_train)

# Predict
meta_test = np.column_stack([m.predict_proba(X_test)[:, 1] for m in base_models])
print("Manual stacking accuracy:", accuracy_score(y_test, meta.predict(meta_test)))

# Same thing with the built-in class (results should be very close)
stack_clf = StackingClassifier(
    estimators=[("lr", base_models[0]), ("svc", base_models[1]), ("dtc", base_models[2])],
    final_estimator=LogisticRegression(),
    cv=5,
)
stack_clf.fit(X_train, y_train)
print("Built-in accuracy:", accuracy_score(y_test, stack_clf.predict(X_test)))


from sklearn.datasets import make_regression
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score

Xr, yr = make_regression(n_samples=1000, n_features=10, n_informative=5, noise=10, random_state=42)
Xr_train, Xr_test, yr_train, yr_test = train_test_split(Xr, yr, test_size=0.3, random_state=42)

base_reg = [LinearRegression(), SVR(), DecisionTreeRegressor(max_depth=3, random_state=42)]

# Out-of-fold predictions (numbers, not probabilities)
meta_train = np.column_stack([cross_val_predict(m, Xr_train, yr_train, cv=5) for m in base_reg])

meta = RidgeCV().fit(meta_train, yr_train)
print("Trust weights:", meta.coef_)

for m in base_reg:
    m.fit(Xr_train, yr_train)

meta_test = np.column_stack([m.predict(Xr_test) for m in base_reg])
print("Manual R2:", r2_score(yr_test, meta.predict(meta_test)))

# Built-in version
stack_reg = StackingRegressor(
    estimators=[("lin", base_reg[0]), ("svr", base_reg[1]), ("dtr", base_reg[2])],
    final_estimator=RidgeCV(),
    cv=5,
)
stack_reg.fit(Xr_train, yr_train)
print("Built-in R2:", r2_score(yr_test, stack_reg.predict(Xr_test)))