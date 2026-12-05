from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier

# Create classification dataset
X, y = make_classification(
    n_samples=500,
    n_features=20,
    n_informative=10,
    n_redundant=2,
    random_state=42
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Decision stump
base_model = DecisionTreeClassifier(
    max_depth=1,
    random_state=42
)

# AdaBoost classifier
abc = AdaBoostClassifier(
    estimator=base_model,
    n_estimators=100,
    random_state=42
)

# Train model
abc.fit(X_train, y_train)

# Prediction
y_pred = abc.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))