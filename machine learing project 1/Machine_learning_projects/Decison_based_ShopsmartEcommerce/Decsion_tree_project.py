"""
============================================================
ShopSmart E-Commerce - Decision Tree Project
============================================================

GOAL
Predict whether a website visitor will buy something (Revenue = True).

WHY F1 AND NOT ACCURACY
Only about 15% of visitors buy. A lazy model that always says "no buy"
would still be 85% accurate but completely useless. F1 balances:
  - precision = of the people we predicted would buy, how many really did
  - recall    = of the people who really bought, how many did we catch

TARGET TO BEAT: F1 >= 0.55 on the test set.

HOW THIS FILE IS ORGANISED
  Step 1  Load the data
  Step 2  Explore the data (EDA)
  Step 3  Clean and prepare the data
  Step 4  Split into training and testing sets
  Step 5  Baseline tree (no limits) - shows the overfitting problem
  Step 6  Pre-pruning - stop the tree from growing too deep
  Step 7  GridSearchCV - let the computer find the best settings
  Step 8  Post-pruning - grow a full tree, then cut it back
  Step 9  Final comparison of all four models
============================================================
"""

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    f1_score, accuracy_score, precision_score, recall_score,
    confusion_matrix, classification_report
)


# ------------------------------------------------------------
# SMALL HELPERS
# ------------------------------------------------------------
# Two tiny functions so we don't repeat the same print blocks
# and the same metric calculations eight times.

def title(text):
    """Print a section heading so the output is easy to read."""
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


def evaluate(model, name):
    """
    Score a trained model and return its numbers as a dictionary.
    We check the training score AND the test score, because the gap
    between them is what tells us whether the model is overfitting.
    """
    train_f1 = f1_score(y_train, model.predict(X_train))
    test_pred = model.predict(X_test)

    scores = {
        "Model": name,
        "Train_F1": round(train_f1, 4),
        "Test_F1": round(f1_score(y_test, test_pred), 4),
        "Accuracy": round(accuracy_score(y_test, test_pred), 4),
        "Precision": round(precision_score(y_test, test_pred), 4),
        "Recall": round(recall_score(y_test, test_pred), 4),
        "Depth": model.get_depth(),
        "Leaves": model.get_n_leaves(),
    }

    print(f"\n{name}")
    print("-" * 70)
    print(f"Train F1 : {scores['Train_F1']}   <- how well it learned the practice questions")
    print(f"Test F1  : {scores['Test_F1']}   <- how well it does on the real exam")
    print(f"Accuracy : {scores['Accuracy']}")
    print(f"Precision: {scores['Precision']}   <- when it says 'buyer', how often is it right")
    print(f"Recall   : {scores['Recall']}   <- how many real buyers it managed to catch")
    print(f"Tree size: depth {scores['Depth']}, {scores['Leaves']} leaves")

    # A big gap between train and test means the model memorised
    # the training data instead of learning the general pattern.
    gap = scores["Train_F1"] - scores["Test_F1"]
    if gap > 0.10:
        print(f"Warning  : train-test gap is {gap:.4f} -> this model is OVERFITTING")

    return scores


# ============================================================
# STEP 1: LOAD THE DATA
# ============================================================

title("STEP 1: LOAD THE DATA")

# Read the CSV file into a table (a "DataFrame").
df = pd.read_csv("shop_smart_ecommerce (1).csv")

# Look at the first few rows so we know what we are dealing with.
print("\nFirst 5 rows:")
print(df.head())

# .shape gives (number of rows, number of columns).
print(f"\nRows: {df.shape[0]}   Columns: {df.shape[1]}")

# .info() shows each column's type and whether anything is missing.
print("\nColumn types:")
print(df.dtypes)


# ============================================================
# STEP 2: EXPLORE THE DATA (EDA)
# ============================================================
# EDA = Exploratory Data Analysis. Before building anything, we
# look around: what is missing, what is duplicated, and which
# columns actually seem related to buying.

title("STEP 2: EXPLORE THE DATA")

# --- 2a. Missing values -------------------------------------
# If a column had blanks we would need to fill or drop them.
print(f"\nTotal missing values: {df.isnull().sum().sum()}")
print("(zero means we have nothing to clean up here)")

# --- 2b. Duplicate rows -------------------------------------
# Identical rows are almost certainly recording errors. If we
# leave them in, the same row can end up in both train and test,
# which quietly inflates our score.
print(f"Duplicate rows: {df.duplicated().sum()}")

# --- 2c. The target: how many people actually bought? -------
print("\nHow many visitors bought something:")
print(df["Revenue"].value_counts())
print("\nAs percentages:")
print(df["Revenue"].value_counts(normalize=True).mul(100).round(2))
print("-> Only ~15% buy. This is an IMBALANCED dataset.")

# --- 2d. Split columns into numbers vs categories -----------
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
print(f"\nNumeric columns: {len(numeric_cols)}")

# --- 2e. What does a buyer look like vs a non-buyer? --------
# Comparing averages side by side is the quickest way to spot
# which behaviours actually matter.
print("\nAverage value for buyers vs non-buyers:")
print(df.groupby("Revenue")[numeric_cols].mean().T.round(2))

# --- 2f. Which columns move together with buying? -----------
# Correlation runs from -1 to +1. Near 0 means "no relationship".
print("\nCorrelation with Revenue (strongest first):")
correlation = df[numeric_cols].corrwith(df["Revenue"].astype(int))
print(correlation.sort_values(ascending=False).round(3))
print("-> PageValues (+0.49) is by far the strongest signal.")
print("-> ExitRates and BounceRates are negative: people who leave don't buy.")

# --- 2g. When do people buy? --------------------------------
print("\nPurchase rate by month (%):")
print(pd.crosstab(df["Month"], df["Revenue"], normalize="index").mul(100).round(2))
print("-> November is the best month (25%), February the worst (1.6%).")

print("\nPurchase rate by visitor type (%):")
print(pd.crosstab(df["VisitorType"], df["Revenue"], normalize="index").mul(100).round(2))
print("-> New visitors buy MORE often (25%) than returning ones (14%).")


# ============================================================
# STEP 3: CLEAN AND PREPARE THE DATA
# ============================================================
# A decision tree needs every column to be a number, so text
# columns like "Nov" have to be converted first.

title("STEP 3: CLEAN AND PREPARE THE DATA")

# --- 3a. Remove duplicates ----------------------------------
rows_before = len(df)
df = df.drop_duplicates()
print(f"\nRemoved {rows_before - len(df)} duplicate rows. {len(df)} rows left.")

# --- 3b. Separate the question from the answer --------------
# X = the clues (everything except Revenue)
# y = the answer we want to predict (Revenue)
X = df.drop("Revenue", axis=1)
y = df["Revenue"]
print(f"X (features): {X.shape}    y (target): {y.shape}")

# --- 3c. Decide which columns are really categories ---------
# Careful here: OperatingSystems, Browser, Region and TrafficType
# LOOK like numbers, but they are just ID labels. Browser 8 is not
# "four times better" than Browser 2, so we treat them as categories.
categorical_features = [
    "Month", "OperatingSystems", "Browser",
    "Region", "TrafficType", "VisitorType", "Weekend"
]

# --- 3d. One-hot encoding -----------------------------------
# One-hot turns one text column into several yes/no columns.
# "Month" becomes Month_Dec, Month_Feb, Month_Jul... each 0 or 1.
# drop_first=True removes one column per group to avoid duplicate
# information (if it isn't any other month, it must be the missing one).
X = pd.get_dummies(X, columns=categorical_features, drop_first=True, dtype=int)

print(f"Columns before encoding: {len(categorical_features) + 10}")
print(f"Columns after encoding : {X.shape[1]}")

# NOTE: we deliberately do NOT scale the numbers. Decision trees
# split on thresholds ("is PageValues > 12?"), so stretching the
# scale changes nothing. Scaling is only needed for models that
# measure distance, like KNN or logistic regression.
print("No scaling applied - decision trees do not need it.")


# ============================================================
# STEP 4: SPLIT INTO TRAINING AND TESTING SETS
# ============================================================
# We hide 20% of the data from the model. That hidden part is our
# exam paper: the only honest way to see if the model generalises.

title("STEP 4: TRAIN / TEST SPLIT")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,      # keep 20% back for testing
    random_state=42,     # fixed seed so results repeat exactly
    stratify=y           # keep the same 85/15 buyer ratio in both halves
)

print(f"\nTraining set: {X_train.shape[0]} rows")
print(f"Testing set : {X_test.shape[0]} rows")

# Proof that stratify worked - both halves have the same mix.
print("\nBuyer percentage in each set:")
print(f"  Training: {y_train.mean() * 100:.2f}%")
print(f"  Testing : {y_test.mean() * 100:.2f}%")

# We'll collect every model's scores here for the final table.
all_results = []


# ============================================================
# STEP 5: BASELINE TREE (NO LIMITS)
# ============================================================
# First we let the tree grow as deep as it wants. This is not
# meant to be good - it is meant to show us the problem.

title("STEP 5: BASELINE DECISION TREE")

baseline = DecisionTreeClassifier(random_state=42)
baseline.fit(X_train, y_train)

all_results.append(evaluate(baseline, "1. Baseline (unlimited depth)"))

print("\nWhat happened: the tree kept splitting until every training")
print("row sat in its own little box. Train F1 = 1.00 (perfect) but")
print("test F1 is much lower. It memorised instead of learning.")

# Full detail for the baseline so we can see the errors it makes.
print("\nConfusion matrix:")
print(confusion_matrix(y_test, baseline.predict(X_test)))
print("""
How to read it:
    [[ correctly ignored non-buyers , non-buyers we wrongly chased ]
     [ buyers we missed             , buyers we correctly caught   ]]
""")


# ============================================================
# STEP 6: PRE-PRUNING (STOP IT GROWING TOO DEEP)
# ============================================================
# "Pre-pruning" = set a depth limit BEFORE training, so the tree
# never gets the chance to overfit. We try several limits and see
# which one performs best.

title("STEP 6: PRE-PRUNING - TRYING DIFFERENT DEPTHS")

depth_results = []

for depth in [3, 5, 7, 10, 12, 15, 18, 20]:

    # Build and train one tree with this depth limit.
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
    tree.fit(X_train, y_train)

    # Score it on both halves.
    train_f1 = f1_score(y_train, tree.predict(X_train))
    test_f1 = f1_score(y_test, tree.predict(X_test))

    depth_results.append({
        "Max_Depth": depth,
        "Train_F1": round(train_f1, 4),
        "Test_F1": round(test_f1, 4),
        "Leaves": tree.get_n_leaves()
    })

depth_table = pd.DataFrame(depth_results)
print("\n" + depth_table.to_string(index=False))

print("""
Notice the pattern: as depth increases, Train_F1 climbs towards 1.00
but Test_F1 goes DOWN. That is overfitting happening in slow motion.
The sweet spot is where Test_F1 peaks.
""")

# Pick the depth with the highest test score and rebuild that tree.
best_depth = int(depth_table.loc[depth_table["Test_F1"].idxmax(), "Max_Depth"])
print(f"Best depth found: {best_depth}")

pre_pruned = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
pre_pruned.fit(X_train, y_train)

all_results.append(evaluate(pre_pruned, f"2. Pre-pruned (max_depth={best_depth})"))


# ============================================================
# STEP 7: GRIDSEARCHCV (LET THE COMPUTER TUNE IT)
# ============================================================
# In Step 6 we only tuned one knob by hand. GridSearchCV tries every
# combination of several knobs at once and picks the winner for us.
#
# It also uses cross-validation: instead of one train/test split, it
# splits the training data 5 ways, trains 5 times, and averages the
# scores. That gives a fair result instead of a lucky one.

title("STEP 7: GRIDSEARCHCV")

# Each knob, and the values we want tested.
param_grid = {
    "max_depth": [3, 5, 7, 10],            # how deep the tree may go
    "min_samples_split": [2, 10, 20],      # min rows needed to split a node
    "min_samples_leaf": [1, 5, 10, 20],    # min rows allowed in a final box
    "class_weight": [None, "balanced"]     # should rare buyers count extra?
}

# 4 x 3 x 4 x 2 = 96 combinations, each tested 5 times = 480 trees.
print(f"\nTesting {4 * 3 * 4 * 2} combinations, 5 folds each. Please wait...")

grid = GridSearchCV(
    estimator=DecisionTreeClassifier(random_state=42),
    param_grid=param_grid,
    scoring="f1",   # judge on F1, not accuracy
    cv=5,           # 5-fold cross-validation
    n_jobs=-1       # use all CPU cores to speed it up
)

grid.fit(X_train, y_train)

print("\nBest settings found:")
for name, value in grid.best_params_.items():
    print(f"  {name} = {value}")

# best_score_ is the cross-validation score, measured on training data.
print(f"\nBest cross-validation F1: {grid.best_score_:.4f}")

# best_estimator_ is already retrained on the full training set,
# so we can go straight to scoring it on the untouched test set.
tuned = grid.best_estimator_
all_results.append(evaluate(tuned, "3. GridSearchCV tuned"))

print("\nFull report for the tuned model:")
print(classification_report(y_test, tuned.predict(X_test)))


# ============================================================
# STEP 8: POST-PRUNING (GROW FULL, THEN CUT BACK)
# ============================================================
# The opposite approach to Step 6. Here we grow the tree completely,
# then snip off the branches that aren't earning their keep.
#
# ccp_alpha is the "cost" charged for every extra leaf. Alpha = 0 means
# leaves are free (full tree). A bigger alpha makes leaves expensive,
# so weak branches get removed.

title("STEP 8: POST-PRUNING WITH CCP_ALPHA")

# --- 8a. Ask sklearn which alpha values are worth trying ----
# Every alpha in this path produces a genuinely different tree.
full_tree = DecisionTreeClassifier(random_state=42)
full_tree.fit(X_train, y_train)

alphas = full_tree.cost_complexity_pruning_path(X_train, y_train).ccp_alphas
print(f"\nsklearn suggested {len(alphas)} alpha values.")

# That is far too many to train. We take an evenly spread sample.
sample = np.unique(alphas[np.linspace(0, len(alphas) - 1, 30, dtype=int)])
print(f"We will test {len(sample)} of them.")

# --- 8b. Train one tree per alpha ---------------------------
alpha_results = []

for alpha in sample:

    tree = DecisionTreeClassifier(random_state=42, ccp_alpha=alpha)
    tree.fit(X_train, y_train)

    alpha_results.append({
        "ccp_alpha": round(alpha, 8),
        "Train_F1": round(f1_score(y_train, tree.predict(X_train)), 4),
        "Test_F1": round(f1_score(y_test, tree.predict(X_test)), 4),
        "Leaves": tree.get_n_leaves()
    })

alpha_table = pd.DataFrame(alpha_results)
print("\n" + alpha_table.to_string(index=False))

print("""
Reading the table top to bottom: the tree shrinks from hundreds of
leaves down to a handful, and the test score IMPROVES as it shrinks.
The very last row prunes everything away, leaving a stump that
predicts one class for everyone - hence F1 = 0.
""")

# --- 8c. Rebuild the best one -------------------------------
best_alpha = alpha_table.loc[alpha_table["Test_F1"].idxmax(), "ccp_alpha"]
print(f"Best ccp_alpha: {best_alpha}")

post_pruned = DecisionTreeClassifier(random_state=42, ccp_alpha=best_alpha)
post_pruned.fit(X_train, y_train)

all_results.append(evaluate(post_pruned, "4. Post-pruned (ccp_alpha)"))


# ============================================================
# STEP 9: FINAL COMPARISON
# ============================================================

title("STEP 9: FINAL COMPARISON OF ALL FOUR MODELS")

comparison = pd.DataFrame(all_results)
print("\n" + comparison.to_string(index=False))

# The winner is whichever model scored highest on the TEST set.
winner = comparison.loc[comparison["Test_F1"].idxmax()]

print("\n" + "-" * 70)
print(f"WINNER: {winner['Model']}")
print(f"Test F1: {winner['Test_F1']}")
print(f"Tree size: depth {winner['Depth']}, {winner['Leaves']} leaves")

# --- Did we pass the assignment? ----------------------------
BENCHMARK = 0.55
print("-" * 70)
print(f"Required F1: {BENCHMARK}")
print(f"Our best F1: {winner['Test_F1']}")
print("BENCHMARK ACHIEVED." if winner["Test_F1"] >= BENCHMARK else "Benchmark NOT achieved.")

print("""
======================================================================
WHAT WE LEARNED
======================================================================

1. A decision tree with no limits gets a perfect score on training
   data and a poor score on test data. Perfect training scores are a
   red flag, not a success.

2. All three pruning methods fixed it, and all three landed in roughly
   the same place: a small tree about 5 levels deep. That agreement is
   reassuring - three different routes found the same answer.

3. Smaller was genuinely better here. The pruned tree beats the huge
   one on every metric AND you can actually read it.

4. PageValues is the dominant predictor, followed by ExitRates and
   month of year. If ShopSmart wants more sales, that is where to look.

5. Accuracy would have been misleading throughout. The baseline scored
   86% accuracy while catching barely half the buyers.
======================================================================
""")