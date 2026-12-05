from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn import datasets
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# 1. Load Iris dataset
df = datasets.load_iris(as_frame=True).frame

print("\n===== FIRST 5 ROWS =====")
print(df.head())

# 2. Check missing values
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# 3. Check dataset shape
print("\n===== DATASET SHAPE =====")
print(df.shape)

# 4. Separate input features and target
X = df.drop("target", axis=1)
y = df["target"]

print("\n===== INPUT FEATURES X =====")
print(X.head())

print("\n===== TARGET y =====")
print(y.head())

# 5. Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

print("\n===== TRAIN / TEST SHAPES =====")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

# 6. Scale features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n===== FIRST 5 SCALED TRAINING ROWS =====")
print(X_train_scaled[:5])

# =========================================================
# 7. RBF KERNEL
# =========================================================

print("\n\n========== RBF KERNEL ==========")

svc_rbf = SVC(kernel="rbf")

svc_rbf.fit(X_train_scaled, y_train)

y_pred_rbf = svc_rbf.predict(X_test_scaled)

print("\nActual:")
print(y_test.values)

print("\nPredicted:")
print(y_pred_rbf)

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred_rbf))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_rbf))


# =========================================================
# 8. LINEAR KERNEL
# =========================================================

print("\n\n========== LINEAR KERNEL ==========")

svc_linear = SVC(kernel="linear")

svc_linear.fit(X_train_scaled, y_train)

y_pred_linear = svc_linear.predict(X_test_scaled)

print("\nPredicted:")
print(y_pred_linear)

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred_linear))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_linear))


# =========================================================
# 9. POLYNOMIAL KERNEL
# =========================================================

print("\n\n========== POLYNOMIAL KERNEL ==========")

svc_poly = SVC(
    kernel="poly",
    degree=3
)

svc_poly.fit(X_train_scaled, y_train)

y_pred_poly = svc_poly.predict(X_test_scaled)

print("\nPredicted:")
print(y_pred_poly)

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred_poly))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_poly))


# =========================================================
# 10. SIGMOID KERNEL
# =========================================================

print("\n\n========== SIGMOID KERNEL ==========")

svc_sigmoid = SVC(kernel="sigmoid")

svc_sigmoid.fit(X_train_scaled, y_train)

y_pred_sigmoid = svc_sigmoid.predict(X_test_scaled)

print("\nPredicted:")
print(y_pred_sigmoid)

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred_sigmoid))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_sigmoid))


# =========================================================
# 11. COMPARE ALL KERNELS
# =========================================================

print("\n\n========== FINAL COMPARISON ==========")

print(
    "RBF Accuracy:",
    accuracy_score(y_test, y_pred_rbf)
)

print(
    "Linear Accuracy:",
    accuracy_score(y_test, y_pred_linear)
)

print(
    "Polynomial Accuracy:",
    accuracy_score(y_test, y_pred_poly)
)

print(
    "Sigmoid Accuracy:",
    accuracy_score(y_test, y_pred_sigmoid)
)

# =========================================================
# 12. TEST DIFFERENT C VALUES FOR RBF KERNEL
# =========================================================

C_vals = [0.5, 1, 2, 3, 4, 5]

print("\n\n========== RBF WITH DIFFERENT C VALUES ==========")

for c_val in C_vals:

    svc_c = SVC(
        C=c_val,
        kernel="rbf"
    )

    svc_c.fit(X_train_scaled, y_train)

    y_pred_c = svc_c.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred_c)

    print("\nC value:", c_val)
    print("Accuracy:", accuracy)


\\


#hyper parmeter tuning using Gridsearhccv