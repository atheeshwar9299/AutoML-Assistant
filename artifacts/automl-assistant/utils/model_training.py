import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, GridSearchCV, train_test_split
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    RandomForestRegressor, GradientBoostingRegressor
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.svm import SVC, SVR
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    mean_squared_error, r2_score, mean_absolute_error,
    classification_report, confusion_matrix
)
import warnings
warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    HAS_LGBM = True
except (ImportError, OSError):
    HAS_LGBM = False


CLASSIFIERS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}

REGRESSORS = {
    "Ridge": Ridge(random_state=42),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
}

if HAS_XGB:
    CLASSIFIERS["XGBoost"] = XGBClassifier(random_state=42, eval_metric="logloss", verbosity=0)
    REGRESSORS["XGBoost"] = XGBRegressor(random_state=42, verbosity=0)

if HAS_LGBM:
    CLASSIFIERS["LightGBM"] = LGBMClassifier(random_state=42, verbose=-1)
    REGRESSORS["LightGBM"] = LGBMRegressor(random_state=42, verbose=-1)


PARAM_GRIDS = {
    "Random Forest": {
        "n_estimators": [50, 100],
        "max_depth": [None, 5, 10],
    },
    "Gradient Boosting": {
        "n_estimators": [50, 100],
        "learning_rate": [0.05, 0.1],
    },
    "XGBoost": {
        "n_estimators": [50, 100],
        "learning_rate": [0.05, 0.1],
        "max_depth": [3, 5],
    },
    "LightGBM": {
        "n_estimators": [50, 100],
        "learning_rate": [0.05, 0.1],
    },
}


def train_and_compare(X, y, task_type, cv=5):
    models = CLASSIFIERS if task_type == "classification" else REGRESSORS
    scoring = "accuracy" if task_type == "classification" else "r2"

    results = []
    trained_models = {}

    for name, model in models.items():
        try:
            scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
            results.append({
                "Model": name,
                "CV Score (mean)": scores.mean(),
                "CV Score (std)": scores.std(),
            })
            model.fit(X, y)
            trained_models[name] = model
        except Exception:
            pass

    results_df = pd.DataFrame(results).sort_values("CV Score (mean)", ascending=False).reset_index(drop=True)
    best_name = results_df.iloc[0]["Model"]
    return results_df, trained_models, best_name


def tune_best_model(model, model_name, X, y, task_type, cv=5):
    param_grid = PARAM_GRIDS.get(model_name)
    if not param_grid:
        return model, {}

    scoring = "accuracy" if task_type == "classification" else "r2"
    grid = GridSearchCV(model, param_grid, cv=cv, scoring=scoring, n_jobs=-1)
    grid.fit(X, y)
    return grid.best_estimator_, grid.best_params_


def evaluate_model(model, X, y, task_type):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    if task_type == "classification":
        metrics = {
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "F1 Score (weighted)": round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4),
            "Precision (weighted)": round(precision_score(y_test, y_pred, average="weighted", zero_division=0), 4),
            "Recall (weighted)": round(recall_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        }
        extra = {
            "classification_report": classification_report(y_test, y_pred),
            "confusion_matrix": confusion_matrix(y_test, y_pred),
            "y_test": y_test,
            "y_pred": y_pred,
        }
    else:
        mse = mean_squared_error(y_test, y_pred)
        metrics = {
            "R² Score": round(r2_score(y_test, y_pred), 4),
            "RMSE": round(np.sqrt(mse), 4),
            "MAE": round(mean_absolute_error(y_test, y_pred), 4),
        }
        extra = {
            "y_test": y_test,
            "y_pred": y_pred,
        }

    return metrics, extra
