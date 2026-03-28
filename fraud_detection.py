# Credit Card Fraud Detection (Without Dataset)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.datasets import make_classification

from imblearn.over_sampling import SMOTE

# Step 1: Create Fake Dataset
X, y = make_classification(
    n_samples=10000,
    n_features=20,
    n_informative=10,
    n_redundant=5,
    n_classes=2,
    weights=[0.98, 0.02],  # Imbalanced data (like real fraud case)
    random_state=42
)

# Convert to DataFrame
data = pd.DataFrame(X)
data['Class'] = y

print("Dataset Created Successfully")
print(data.head())

# Step 2: Check Class Distribution
print("\nClass Distribution:")
print(data['Class'].value_counts())

# Step 3: Split Data
X = data.drop('Class', axis=1)
y = data['Class']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Apply SMOTE
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("\nAfter SMOTE:")
print(pd.Series(y_train_res).value_counts())

# Step 5: Train Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_res, y_train_res)

# Step 6: Prediction
y_pred = model.predict(X_test)

# Step 7: Evaluation
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

roc_score = roc_auc_score(y_test, y_pred)
print("\nROC-AUC Score:", roc_score)

# Step 8: Plot
plt.figure()
pd.Series(y).value_counts().plot(kind='bar')
plt.title("Fraud vs Normal Transactions (Synthetic Data)")
plt.show()