import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.inspection import permutation_importance
import warnings
warnings.filterwarnings("ignore")


def plot_feature_importance(model, feature_names, model_name, top_n=20):
    importance = None

    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
    elif hasattr(model, "coef_"):
        coef = model.coef_
        importance = np.abs(coef).flatten()[:len(feature_names)]

    if importance is None:
        return None

    n = min(top_n, len(feature_names))
    sorted_idx = np.argsort(importance)[-n:]
    features = [feature_names[i] for i in sorted_idx]
    importances = importance[sorted_idx]

    fig = go.Figure(go.Bar(
        x=importances,
        y=features,
        orientation="h",
        marker_color="steelblue",
    ))
    fig.update_layout(
        title=f"Feature Importance — {model_name}",
        xaxis_title="Importance",
        yaxis_title="Feature",
        height=max(400, n * 25),
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def plot_shap_summary(model, X, feature_names, max_display=20):
    try:
        import shap
        shap.initjs()

        if hasattr(model, "feature_importances_"):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X)
        else:
            explainer = shap.LinearExplainer(model, X)
            shap_values = explainer.shap_values(X)

        if isinstance(shap_values, list):
            shap_vals = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        else:
            shap_vals = shap_values

        n = min(max_display, len(feature_names))
        mean_shap = np.abs(shap_vals).mean(axis=0)
        sorted_idx = np.argsort(mean_shap)[-n:]
        features = [feature_names[i] for i in sorted_idx]
        vals = mean_shap[sorted_idx]

        fig = go.Figure(go.Bar(
            x=vals,
            y=features,
            orientation="h",
            marker_color="salmon",
        ))
        fig.update_layout(
            title="SHAP Feature Importance (mean |SHAP value|)",
            xaxis_title="Mean |SHAP Value|",
            yaxis_title="Feature",
            height=max(400, n * 25),
            margin=dict(l=20, r=20, t=50, b=20),
        )
        return fig
    except Exception:
        return None


def plot_confusion_matrix(cm, class_names=None):
    if class_names is None:
        class_names = [str(i) for i in range(len(cm))]

    fig = px.imshow(
        cm,
        text_auto=True,
        color_continuous_scale="Blues",
        labels={"x": "Predicted", "y": "Actual"},
        x=class_names,
        y=class_names,
        title="Confusion Matrix",
    )
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20))
    return fig


def plot_predictions_vs_actual(y_test, y_pred):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(y_test),
        y=list(y_pred),
        mode="markers",
        marker=dict(color="steelblue", opacity=0.6),
        name="Predictions",
    ))
    mn = min(min(y_test), min(y_pred))
    mx = max(max(y_test), max(y_pred))
    fig.add_trace(go.Scatter(
        x=[mn, mx], y=[mn, mx],
        mode="lines",
        line=dict(color="red", dash="dash"),
        name="Perfect fit",
    ))
    fig.update_layout(
        title="Predicted vs Actual",
        xaxis_title="Actual",
        yaxis_title="Predicted",
        height=450,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def plot_cv_comparison(results_df):
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=results_df["Model"],
        y=results_df["CV Score (mean)"],
        error_y=dict(type="data", array=results_df["CV Score (std)"].tolist()),
        marker_color="teal",
    ))
    fig.update_layout(
        title="Model Comparison (Cross-Validation Score)",
        xaxis_title="Model",
        yaxis_title="CV Score",
        height=400,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def plot_data_overview(df: pd.DataFrame):
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty:
        return None

    n_cols = min(4, len(numeric_df.columns))
    cols = numeric_df.columns[:n_cols].tolist()

    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 3))
    if n_cols == 1:
        axes = [axes]
    for ax, col in zip(axes, cols):
        ax.hist(numeric_df[col].dropna(), bins=30, color="steelblue", edgecolor="white")
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("")
    plt.tight_layout()
    return fig


def plot_missing_heatmap(df: pd.DataFrame):
    missing = df.isnull().mean() * 100
    missing = missing[missing > 0]
    if missing.empty:
        return None
    fig = go.Figure(go.Bar(
        x=missing.index.tolist(),
        y=missing.values.tolist(),
        marker_color="coral",
    ))
    fig.update_layout(
        title="Missing Value % per Column",
        xaxis_title="Column",
        yaxis_title="Missing %",
        height=350,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig
