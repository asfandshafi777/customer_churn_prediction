import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_data():
    df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nDataset information:")
    df.info()

    print("\nColumn names:")
    print(df.columns.tolist())
    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nBlank TotalCharges:")
    print((df["TotalCharges"].str.strip() == "").sum())
    print("\nCustomers with blank TotalCharges:")
    print(
        df[df["TotalCharges"].str.strip() == ""][
            ["customerID", "tenure", "TotalCharges", "Churn"]
        ]
    )
    return df


def build_pipeline():
    """Return an unfitted Pipeline: preprocessing + placeholder classifier.
    Asjad replaces the 'model' step during GridSearchCV."""
    # Numeric columns: fill blanks with the median, then scale
    numeric_steps = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # Categorical columns: fill blanks with the most frequent value, then one-hot encode
    # handle_unknown="ignore" -> unseen categories do not crash prediction
    categorical_steps = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    # Pick columns by data type (no hard-coded names)
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_steps, make_column_selector(dtype_include=np.number)),
            ("cat", categorical_steps, make_column_selector(dtype_exclude=np.number)),
        ]
    )

    # Placeholder classifier (Asjad will tune/replace it)
    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )


if __name__ == "__main__":
    data = load_data()

    # Convert TotalCharges into numeric values
    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"].str.strip(), errors="coerce"
    ).fillna(0)

    # Remove customerID
    data = data.drop("customerID", axis=1)

    # Convert Churn Yes/No into 1/0
    data["Churn"] = data["Churn"].map({"Yes": 1, "No": 0})

    # Separate features and target
    X = data.drop("Churn", axis=1)
    y = data["Churn"]

    # Split data into 80% training and 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print("\nTraining data shape:", X_train.shape)
    print("Testing data shape:", X_test.shape)

    # Save cleaned dataset
    data.to_csv("cleaned_churn_data.csv", index=False)

    print("\nCleaned dataset saved successfully!")

    # Save training and testing datasets
    X_train.to_csv("X_train.csv", index=False)
    X_test.to_csv("X_test.csv", index=False)

    y_train.to_csv("y_train.csv", index=False)
    y_test.to_csv("y_test.csv", index=False)

    print("\nTraining and testing datasets saved successfully!")

    print("\nCleaned dataset:")
    print(data.head())

    print("\nNew dataset shape:")
    print(data.shape)

    print("\nNew data types:")
    print(data.dtypes)
