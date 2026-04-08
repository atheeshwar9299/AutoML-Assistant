import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer


def detect_task_type(df: pd.DataFrame, target_col: str):
    target = df[target_col]
    n_unique = target.nunique()
    if target.dtype == "object" or n_unique <= 20:
        return "classification"
    return "regression"


def preprocess_data(df: pd.DataFrame, target_col: str):
    df = df.copy()

    # Drop columns with too many missing values (>60%)
    thresh = 0.6
    cols_to_drop = [c for c in df.columns if df[c].isnull().mean() > thresh and c != target_col]
    df.drop(columns=cols_to_drop, inplace=True)

    feature_cols = [c for c in df.columns if c != target_col]
    numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df[feature_cols].select_dtypes(include=["object", "category"]).columns.tolist()

    # Impute numeric
    if numeric_cols:
        num_imputer = SimpleImputer(strategy="median")
        df[numeric_cols] = num_imputer.fit_transform(df[numeric_cols])

    # Impute categorical
    if cat_cols:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])

    # Encode categoricals
    le_map = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_map[col] = le

    # Handle target column
    target_encoder = None
    if df[target_col].dtype == "object":
        le = LabelEncoder()
        df[target_col] = le.fit_transform(df[target_col].astype(str))
        target_encoder = le

    info = {
        "dropped_cols": cols_to_drop,
        "numeric_cols": numeric_cols,
        "cat_cols": cat_cols,
        "le_map": le_map,
        "target_encoder": target_encoder,
        "feature_cols": [c for c in df.columns if c != target_col],
    }
    return df, info


def engineer_features(df: pd.DataFrame, target_col: str, info: dict):
    df = df.copy()
    numeric_cols = [c for c in info["numeric_cols"] if c in df.columns and c != target_col]

    # Add interaction features for top numeric pairs (up to 3 pairs)
    if len(numeric_cols) >= 2:
        pairs = [(numeric_cols[i], numeric_cols[j])
                 for i in range(min(3, len(numeric_cols)))
                 for j in range(i + 1, min(4, len(numeric_cols)))]
        for a, b in pairs[:3]:
            df[f"{a}_x_{b}"] = df[a] * df[b]

    # Log transform skewed numeric features
    for col in numeric_cols:
        skewness = df[col].skew()
        if abs(skewness) > 1.5 and df[col].min() > 0:
            df[f"{col}_log"] = np.log1p(df[col])

    return df
