
# ==========================================
# CUSTOMER CHURN PREDICTION
# PHASE 1: LIBRARY IMPORTS
# ==========================================

# Data manipulation
import pandas as pd
import numpy as np

# Data visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Machine learning utilities
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Machine learning models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from xgboost import XGBClassifier

# Model evaluation
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# Handle class imbalance
from imblearn.over_sampling import SMOTE

# Save trained models
import joblib

# File and directory management
import os

print("All required libraries imported successfully!")


# ==========================================
# PHASE 2: DATASET LOADING
# ==========================================

# Create project directories if they don't exist
os.makedirs("dataset", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# Dataset path
file_path = "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"

print("\nProject folders checked successfully!")


# Load the CSV dataset
file_path = "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(file_path)

print("\nDataset loaded successfully!")


# Display first 5 rows
print("\nFIRST FIVE RECORDS:")
print(df.head())


# Display number of rows and columns
print("\nDATASET SHAPE:")
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])


# Display all column names
print("\nCOLUMN NAMES:")
print(df.columns.tolist())


# Display information about the dataset
print("\nDATASET INFORMATION:")
df.info()


# Statistical summary of numerical columns
print("\nSTATISTICAL SUMMARY:")
print(df.describe())


# Check missing values in each column
print("\nMISSING VALUES:")
print(df.isnull().sum())


# Check duplicate records
print("\nDUPLICATE RECORDS:")
print("Number of duplicates:", df.duplicated().sum())



# ==========================================
# CUSTOMER CHURN PREDICTION
# PHASE 1 AND PHASE 2
# ==========================================

# PHASE 1: IMPORT LIBRARIES

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from imblearn.over_sampling import SMOTE
import joblib
import os

print("All required libraries imported successfully!")


# PHASE 2: DATASET LOADING

os.makedirs("dataset", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

file_path = "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(file_path)

print("\nDataset loaded successfully!")

# Display first five records
print("\nFIRST FIVE RECORDS:")
print(df.head())

# Dataset dimensions
print("\nDATASET SHAPE:")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# Column names
print("\nCOLUMN NAMES:")
print(df.columns.tolist())

# Dataset information
print("\nDATASET INFORMATION:")
df.info()

# Statistical summary
print("\nSTATISTICAL SUMMARY:")
print(df.describe())

# Missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Duplicate records
print("\nDUPLICATE RECORDS:")
print("Number of duplicates:", df.duplicated().sum())

print("\nPHASE 1 AND PHASE 2 COMPLETED!")


# ==========================================
# PHASE 3: DATA CLEANING AND PREPROCESSING
# STEP 1: REMOVE UNNECESSARY COLUMNS
# ==========================================

# Remove customerID column
df = df.drop("customerID", axis=1)

print("\ncustomerID column removed successfully!")

print("Updated dataset shape:", df.shape)


# ==========================================
# STEP 2: CONVERT TOTALCHARGES TO NUMERIC
# ==========================================

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

print("\nTotalCharges converted into numerical format!")

print(df["TotalCharges"].dtype)


# ==========================================
# STEP 3: CHECK MISSING VALUES
# ==========================================

print("\nMISSING VALUES AFTER CONVERSION:")

print(df.isnull().sum())


# ==========================================
# STEP 4: HANDLE MISSING VALUES
# ==========================================

df["TotalCharges"] = df["TotalCharges"].fillna(0)

print("\nMissing values handled successfully!")

print(df.isnull().sum())


# ==========================================
# STEP 5: REMOVE DUPLICATES
# ==========================================

print("\nDuplicate records before removal:")

print(df.duplicated().sum())

df = df.drop_duplicates()

print("\nDuplicate records removed!")

print("Updated dataset shape:", df.shape)


# ==========================================
# STEP 6: ENCODE TARGET VARIABLE
# ==========================================

df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

print("\nChurn column converted into numerical values!")

print(df["Churn"].value_counts())


# ==========================================
# STEP 7: SEPARATE FEATURES AND TARGET
# ==========================================

# Input features
X = df.drop("Churn", axis=1)

# Target variable
y = df["Churn"]

print("\nFEATURES AND TARGET SEPARATED!")

print("Input features shape:", X.shape)
print("Target variable shape:", y.shape)


# ==========================================
# STEP 8: IDENTIFY COLUMN TYPES
# ==========================================

numerical_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()

print("\nNUMERICAL COLUMNS:")
print(numerical_columns)

print("\nCATEGORICAL COLUMNS:")
print(categorical_columns)



# ==========================================
# PHASE 4: EXPLORATORY DATA ANALYSIS (EDA)
# STEP 1: CHURN DISTRIBUTION
# ==========================================

plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Churn")

plt.title("Customer Churn Distribution")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")

plt.xticks([0, 1], ["Stayed", "Churned"])

plt.savefig("outputs/churn_distribution.png")
plt.show()


# ==========================================
# STEP 2: CHURN BASED ON CONTRACT TYPE
# ==========================================

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Contract",
    hue="Churn"
)

plt.title("Customer Churn Based on Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")

plt.legend(
    title="Churn",
    labels=["Stayed", "Churned"]
)

plt.savefig("outputs/contract_churn.png")
plt.show()


# ==========================================
# STEP 3: CHURN BASED ON CUSTOMER TENURE
# ==========================================

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="tenure",
    hue="Churn",
    bins=30,
    multiple="stack"
)

plt.title("Customer Churn Based on Tenure")
plt.xlabel("Tenure (Months)")
plt.ylabel("Number of Customers")

plt.savefig("outputs/tenure_churn.png")
plt.show()


# ==========================================
# STEP 4: CHURN BASED ON MONTHLY CHARGES
# ==========================================

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Churn",
    y="MonthlyCharges"
)

plt.title("Monthly Charges vs Customer Churn")
plt.xlabel("Churn (0 = Stayed, 1 = Churned)")
plt.ylabel("Monthly Charges")

plt.xticks([0, 1], ["Stayed", "Churned"])

plt.savefig("outputs/monthly_charges_churn.png")
plt.show()


# ==========================================
# STEP 5: CORRELATION HEATMAP
# ==========================================

# Select numerical columns
numeric_df = df.select_dtypes(
    include=["int64", "float64"]
)

# Calculate correlation
correlation = numeric_df.corr()

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.savefig("outputs/correlation_heatmap.png")
plt.show()


# ==========================================
# PHASE 5: FEATURE PREPROCESSING
# STEP 1: SEPARATE FEATURES AND TARGET
# ==========================================

X = df.drop("Churn", axis=1)

y = df["Churn"]

print("\nInput features:", X.shape)
print("Target variable:", y.shape)


# ==========================================
# STEP 2: IDENTIFY COLUMN TYPES
# ==========================================

numerical_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()

print("\nNumerical columns:")
print(numerical_columns)

print("\nCategorical columns:")
print(categorical_columns)


# ==========================================
# STEP 3: TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining and testing split completed!")

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)


# ==========================================
# STEP 4: NUMERICAL PREPROCESSING
# ==========================================

from sklearn.impute import SimpleImputer

numerical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

print("\nNumerical preprocessing pipeline created!")


# ==========================================
# STEP 5: CATEGORICAL PREPROCESSING
# ==========================================

categorical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ]
)

print("\nCategorical preprocessing pipeline created!")


# ==========================================
# STEP 6: COMBINE PREPROCESSING PIPELINES
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_columns),
        ("cat", categorical_transformer, categorical_columns)
    ]
)

print("\nCombined preprocessing pipeline created!")


# ==========================================
# STEP 7: TRANSFORM TRAINING DATA
# ==========================================

X_train_processed = preprocessor.fit_transform(X_train)

print("\nTraining data preprocessing completed!")

print("Processed training shape:", X_train_processed.shape)


# ==========================================
# STEP 8: TRANSFORM TESTING DATA
# ==========================================

X_test_processed = preprocessor.transform(X_test)

print("\nTesting data preprocessing completed!")

print("Processed testing shape:", X_test_processed.shape)


# ==========================================
# STEP 9: VERIFY PREPROCESSED DATA
# ==========================================

print("\nFINAL PREPROCESSING SUMMARY")

print("Original feature count:", X.shape[1])

print("Processed training shape:", X_train_processed.shape)

print("Processed testing shape:", X_test_processed.shape)

print("\nPHASE 5 COMPLETED SUCCESSFULLY!")

from sklearn.linear_model import LogisticRegression


# ==========================================
# PHASE 6: LOGISTIC REGRESSION
# STEP 1: CREATE MODEL PIPELINE
# ==========================================

logistic_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            )
        )
    ]
)

print("\nLogistic Regression model created!")


# ==========================================
# STEP 2: TRAIN LOGISTIC REGRESSION
# ==========================================

logistic_model.fit(X_train, y_train)

print("\nLogistic Regression model trained successfully!")


# ==========================================
# STEP 3: MAKE PREDICTIONS
# ==========================================

y_pred_lr = logistic_model.predict(X_test)

# Predict probabilities
y_prob_lr = logistic_model.predict_proba(X_test)[:, 1]

print("\nPredictions completed!")

print("First 10 predictions:")
print(y_pred_lr[:10])

print("\nFirst 10 churn probabilities:")
print(y_prob_lr[:10])


# ==========================================
# STEP 4: EVALUATE LOGISTIC REGRESSION
# ==========================================

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

accuracy_lr = accuracy_score(y_test, y_pred_lr)

precision_lr = precision_score(
    y_test, y_pred_lr, zero_division=0
)

recall_lr = recall_score(
    y_test, y_pred_lr, zero_division=0
)

f1_lr = f1_score(
    y_test, y_pred_lr, zero_division=0
)

roc_auc_lr = roc_auc_score(y_test, y_prob_lr)

print("\nLOGISTIC REGRESSION PERFORMANCE")

print("Accuracy:", round(accuracy_lr, 4))
print("Precision:", round(precision_lr, 4))
print("Recall:", round(recall_lr, 4))
print("F1 Score:", round(f1_lr, 4))
print("ROC-AUC:", round(roc_auc_lr, 4))


# ==========================================
# STEP 5: CLASSIFICATION REPORT
# ==========================================

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        y_pred_lr,
        target_names=["Stayed", "Churned"],
        zero_division=0
    )
)


# ==========================================
# STEP 6: CONFUSION MATRIX
# ==========================================

cm_lr = confusion_matrix(y_test, y_pred_lr)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm_lr,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Stayed", "Churned"],
    yticklabels=["Stayed", "Churned"]
)

plt.title("Logistic Regression - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("outputs/logistic_confusion_matrix.png")
plt.show()


# ==========================================
# STEP 7: SAVE LOGISTIC REGRESSION MODEL
# ==========================================

joblib.dump(
    logistic_model,
    "models/logistic_regression_model.pkl"
)

print("\nLogistic Regression model saved successfully!")
print("\nPHASE 6 COMPLETED SUCCESSFULLY!")
