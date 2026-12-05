# ---------------------------------------------------------
# VOTING CLASSIFIER (classification)
# ---------------------------------------------------------
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# 1. Create data
X, y = make_classification(
    n_samples=5000,
    n_features=20,
    n_informative=5,
    n_redundant=2,
    random_state=42,
)

# 2. Split into train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 3. Create the different models (heterogeneous ensemble)
lr = LogisticRegression(max_iter=1000)
svc = SVC(probability=True, random_state=42)  # probability=True is needed for soft voting
dtc = DecisionTreeClassifier(max_depth=3, random_state=42)

# 4. Create the voting classifier ("hard" = majority vote, "soft" = average probabilities)
voting_clf = VotingClassifier(
    estimators=[("lr", lr), ("svc", svc), ("dtc", dtc)],
    voting="soft",
)

# 5. Train and predict
voting_clf.fit(X_train, y_train)
y_pred = voting_clf.predict(X_test)

# 6. Evaluate (always: y_test first, y_pred second)
print("Voting Classifier accuracy:", accuracy_score(y_test, y_pred))
print("Classification report:\n", classification_report(y_test, y_pred))

# 7. Compare with each single model
for name, model in [("LogisticRegression", lr), ("SVC", svc), ("DecisionTree", dtc)]:
    model.fit(X_train, y_train)
    print(name, "accuracy:", accuracy_score(y_test, model.predict(X_test)))


# ---------------------------------------------------------
# VOTING REGRESSOR (regression)
# ---------------------------------------------------------
from sklearn.datasets import make_regression
from sklearn.ensemble import VotingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

# 1. Create data
Xr, yr = make_regression(
    n_samples=1000,
    n_features=10,
    n_informative=5,
    noise=10,
    random_state=42,
)

# 2. Split
Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    Xr, yr, test_size=0.3, random_state=42
)

# 3. Create the different models
lin_reg = LinearRegression()
svr = SVR()
dtr = DecisionTreeRegressor(max_depth=3, random_state=42)

# 4. Create the voting regressor (it averages the predictions)
voting_reg = VotingRegressor(
    estimators=[("lin_reg", lin_reg), ("svr", svr), ("dtr", dtr)]
)

# 5. Train and predict
voting_reg.fit(Xr_train, yr_train)
yr_pred = voting_reg.predict(Xr_test)

# 6. Evaluate
print("\nVoting Regressor MSE:", mean_squared_error(yr_test, yr_pred))
print("Voting Regressor R2 score:", r2_score(yr_test, yr_pred))

# 7. Compare with each single model
for name, model in [("LinearRegression", lin_reg), ("SVR", svr), ("DecisionTree", dtr)]:
    model.fit(Xr_train, yr_train)
    print(name, "R2 score:", r2_score(yr_test, model.predict(Xr_test)))