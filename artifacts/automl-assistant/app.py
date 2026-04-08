import streamlit as st
import pandas as pd
import numpy as np
import joblib
import io
import warnings
warnings.filterwarnings("ignore")

from utils.preprocessing import detect_task_type, preprocess_data, engineer_features
from utils.model_training import train_and_compare, tune_best_model, evaluate_model
from utils.visualization import (
    plot_feature_importance,
    plot_shap_summary,
    plot_confusion_matrix,
    plot_predictions_vs_actual,
    plot_cv_comparison,
    plot_data_overview,
    plot_missing_heatmap,
)

st.set_page_config(
    page_title="AutoML Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------ Session state -------
for key in ["df", "processed_df", "prep_info", "task_type", "target_col",
            "results_df", "trained_models", "best_model_name",
            "tuned_model", "best_params", "metrics", "extra_metrics",
            "feature_names", "X", "y"]:
    if key not in st.session_state:
        st.session_state[key] = None


def reset_downstream(from_step):
    steps = ["processed_df", "prep_info", "task_type", "results_df",
             "trained_models", "best_model_name", "tuned_model",
             "best_params", "metrics", "extra_metrics", "feature_names", "X", "y"]
    if from_step == "upload":
        for s in steps:
            st.session_state[s] = None
        st.session_state["target_col"] = None
    elif from_step == "target":
        for s in steps:
            st.session_state[s] = None
    elif from_step == "preprocess":
        for s in ["results_df", "trained_models", "best_model_name",
                  "tuned_model", "best_params", "metrics", "extra_metrics"]:
            st.session_state[s] = None


# -------- Sidebar ----------
with st.sidebar:
    st.title("🤖 AutoML Assistant")
    st.markdown("Upload a CSV dataset and let the app handle the full ML pipeline automatically.")
    st.divider()

    uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])
    if uploaded_file:
        if st.session_state["df"] is None or uploaded_file.name != st.session_state.get("_last_file"):
            try:
                df = pd.read_csv(uploaded_file)
                st.session_state["df"] = df
                st.session_state["_last_file"] = uploaded_file.name
                reset_downstream("upload")
                st.success(f"Loaded: {df.shape[0]} rows × {df.shape[1]} columns")
            except Exception as e:
                st.error(f"Error reading file: {e}")

    if st.session_state["df"] is not None:
        df = st.session_state["df"]
        target_col = st.selectbox("Select Target Column", df.columns.tolist(),
                                  index=len(df.columns) - 1,
                                  key="target_selector")
        if target_col != st.session_state["target_col"]:
            st.session_state["target_col"] = target_col
            reset_downstream("target")

        st.divider()
        st.markdown("**Settings**")
        cv_folds = st.slider("Cross-Validation Folds", 3, 10, 5)
        engineer = st.checkbox("Feature Engineering", value=True)
        tune = st.checkbox("Hyperparameter Tuning (Best Model)", value=True)

    st.divider()
    st.caption("Built with Streamlit · scikit-learn · SHAP · Plotly")


# ---- Main content -----
st.title("AutoML Assistant")

if st.session_state["df"] is None:
    st.info("👈 Upload a CSV file from the sidebar to get started.")
    st.markdown("""
    ### What this app does:
    - **Data Preprocessing** — handles missing values, encodes categories, scales features
    - **Feature Engineering** — creates interaction terms and log transforms
    - **Model Training** — trains and compares multiple ML algorithms
    - **Hyperparameter Tuning** — optimizes the best model automatically
    - **Performance Metrics** — detailed evaluation with charts
    - **SHAP Explanations** — explains what features drive predictions
    - **Instant Predictions** — test new inputs in real time
    """)
    st.stop()

df = st.session_state["df"]
target_col = st.session_state["target_col"]

tabs = st.tabs(["📊 Data Overview", "⚙️ Preprocessing", "🏆 Model Training", "📈 Performance", "🔍 Explanations", "🎯 Predict"])

# ===================== TAB 1: DATA OVERVIEW =====================
with tabs[0]:
    st.subheader("Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Numeric Features", df.select_dtypes(include=[np.number]).shape[1])
    col4.metric("Categorical Features", df.select_dtypes(include=["object"]).shape[1])

    st.markdown("**Sample Data (first 5 rows)**")
    st.dataframe(df.head(), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Column Data Types**")
        dtype_df = pd.DataFrame({"Column": df.dtypes.index, "Type": df.dtypes.values.astype(str),
                                  "Non-Null": df.notnull().sum().values,
                                  "Missing %": (df.isnull().mean() * 100).round(1).values})
        st.dataframe(dtype_df, use_container_width=True)

    with col_b:
        st.markdown("**Basic Statistics**")
        st.dataframe(df.describe().round(3), use_container_width=True)

    miss_fig = plot_missing_heatmap(df)
    if miss_fig:
        st.plotly_chart(miss_fig, use_container_width=True)
    else:
        st.success("✅ No missing values detected!")

    overview_fig = plot_data_overview(df)
    if overview_fig:
        st.markdown("**Feature Distributions (numeric, first 4)**")
        st.pyplot(overview_fig)


# ===================== TAB 2: PREPROCESSING =====================
with tabs[1]:
    st.subheader("Data Preprocessing & Feature Engineering")

    if st.button("🚀 Run Preprocessing", type="primary"):
        with st.spinner("Preprocessing data..."):
            try:
                processed_df, prep_info = preprocess_data(df, target_col)
                if engineer:
                    processed_df = engineer_features(processed_df, target_col, prep_info)
                task_type = detect_task_type(df, target_col)
                feature_names = [c for c in processed_df.columns if c != target_col]
                X = processed_df[feature_names].values
                y = processed_df[target_col].values

                st.session_state["processed_df"] = processed_df
                st.session_state["prep_info"] = prep_info
                st.session_state["task_type"] = task_type
                st.session_state["feature_names"] = feature_names
                st.session_state["X"] = X
                st.session_state["y"] = y
                reset_downstream("preprocess")
                st.success("✅ Preprocessing complete!")
            except Exception as e:
                st.error(f"Preprocessing failed: {e}")

    if st.session_state["processed_df"] is not None:
        proc = st.session_state["processed_df"]
        info = st.session_state["prep_info"]
        task_type = st.session_state["task_type"]

        col1, col2, col3 = st.columns(3)
        col1.metric("Task Type", task_type.capitalize())
        col2.metric("Features after processing", len(st.session_state["feature_names"]))
        col3.metric("Target Classes" if task_type == "classification" else "Target Range",
                    str(proc[target_col].nunique()) if task_type == "classification"
                    else f"{proc[target_col].min():.1f} – {proc[target_col].max():.1f}")

        if info["dropped_cols"]:
            st.warning(f"Dropped columns (>60% missing): {', '.join(info['dropped_cols'])}")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Encoded Categorical Columns**")
            if info["cat_cols"]:
                st.write(", ".join(info["cat_cols"]))
            else:
                st.write("None")
        with col_b:
            st.markdown("**Numeric Columns**")
            st.write(", ".join(info["numeric_cols"]) if info["numeric_cols"] else "None")

        if engineer:
            new_feats = [f for f in st.session_state["feature_names"] if "_x_" in f or "_log" in f]
            if new_feats:
                st.markdown("**Engineered Features Added**")
                st.write(", ".join(new_feats))

        st.markdown("**Processed Data Preview**")
        st.dataframe(proc.head(), use_container_width=True)


# ===================== TAB 3: MODEL TRAINING =====================
with tabs[2]:
    st.subheader("Model Training & Selection")

    if st.session_state["X"] is None:
        st.info("Complete the Preprocessing step first.")
    else:
        if st.button("🏋️ Train All Models", type="primary"):
            X = st.session_state["X"]
            y = st.session_state["y"]
            task_type = st.session_state["task_type"]

            with st.spinner("Training models with cross-validation... this may take a moment."):
                try:
                    results_df, trained_models, best_name = train_and_compare(X, y, task_type, cv=cv_folds)
                    st.session_state["results_df"] = results_df
                    st.session_state["trained_models"] = trained_models
                    st.session_state["best_model_name"] = best_name

                    best_model = trained_models[best_name]
                    if tune:
                        with st.spinner(f"Tuning {best_name}..."):
                            tuned_model, best_params = tune_best_model(
                                best_model, best_name, X, y, task_type, cv=cv_folds)
                    else:
                        tuned_model = best_model
                        best_params = {}

                    st.session_state["tuned_model"] = tuned_model
                    st.session_state["best_params"] = best_params

                    metrics, extra = evaluate_model(tuned_model, X, y, task_type)
                    st.session_state["metrics"] = metrics
                    st.session_state["extra_metrics"] = extra
                    st.success(f"✅ Best model: **{best_name}**")
                except Exception as e:
                    st.error(f"Training failed: {e}")

        if st.session_state["results_df"] is not None:
            results_df = st.session_state["results_df"]
            best_name = st.session_state["best_model_name"]

            st.markdown("**Model Comparison**")
            st.dataframe(
                results_df.style.highlight_max(subset=["CV Score (mean)"], color="#d4edda"),
                use_container_width=True
            )

            fig_cv = plot_cv_comparison(results_df)
            st.plotly_chart(fig_cv, use_container_width=True)

            st.markdown(f"**Best Model: `{best_name}`**")
            if st.session_state["best_params"]:
                st.json(st.session_state["best_params"])
            else:
                st.write("No tuning applied (default parameters).")


# ===================== TAB 4: PERFORMANCE =====================
with tabs[3]:
    st.subheader("Model Performance Metrics")

    if st.session_state["metrics"] is None:
        st.info("Train models first to see performance metrics.")
    else:
        metrics = st.session_state["metrics"]
        extra = st.session_state["extra_metrics"]
        task_type = st.session_state["task_type"]
        best_name = st.session_state["best_model_name"]

        st.markdown(f"**Evaluation of: `{best_name}` (tuned)**")
        cols = st.columns(len(metrics))
        for col, (name, val) in zip(cols, metrics.items()):
            col.metric(name, val)

        if task_type == "classification":
            cm = extra.get("confusion_matrix")
            if cm is not None:
                target_vals = df[target_col].astype(str).unique().tolist()
                class_names = target_vals[:len(cm)]
                fig_cm = plot_confusion_matrix(cm, class_names)
                st.plotly_chart(fig_cm, use_container_width=True)

            if "classification_report" in extra:
                st.markdown("**Classification Report**")
                st.text(extra["classification_report"])
        else:
            y_test = extra.get("y_test")
            y_pred = extra.get("y_pred")
            if y_test is not None and y_pred is not None:
                fig_pred = plot_predictions_vs_actual(y_test, y_pred)
                st.plotly_chart(fig_pred, use_container_width=True)


# ===================== TAB 5: EXPLANATIONS =====================
with tabs[4]:
    st.subheader("Model Explanations")

    if st.session_state["tuned_model"] is None:
        st.info("Train models first to see feature explanations.")
    else:
        model = st.session_state["tuned_model"]
        feature_names = st.session_state["feature_names"]
        best_name = st.session_state["best_model_name"]
        X = st.session_state["X"]

        st.markdown("**Feature Importance**")
        fig_imp = plot_feature_importance(model, feature_names, best_name)
        if fig_imp:
            st.plotly_chart(fig_imp, use_container_width=True)
        else:
            st.info("Feature importance not available for this model type.")

        st.divider()
        st.markdown("**SHAP Explanations**")
        with st.spinner("Computing SHAP values (may take a moment)..."):
            sample_X = X[:min(200, len(X))]
            fig_shap = plot_shap_summary(model, sample_X, feature_names)
        if fig_shap:
            st.plotly_chart(fig_shap, use_container_width=True)
            st.caption("SHAP values show the average impact of each feature on model output.")
        else:
            st.warning("SHAP explanations not available for this model type.")


# ===================== TAB 6: PREDICT =====================
with tabs[5]:
    st.subheader("Make Predictions")

    if st.session_state["tuned_model"] is None:
        st.info("Train models first to enable predictions.")
    else:
        model = st.session_state["tuned_model"]
        feature_names = st.session_state["feature_names"]
        prep_info = st.session_state["prep_info"]
        task_type = st.session_state["task_type"]
        proc_df = st.session_state["processed_df"]

        st.markdown("**Enter feature values for prediction:**")

        pred_method = st.radio("Input method", ["Manual Input", "Upload CSV for Batch Prediction"], horizontal=True)

        if pred_method == "Manual Input":
            input_values = {}
            cols = st.columns(min(3, len(feature_names)))
            for i, feat in enumerate(feature_names):
                col = cols[i % len(cols)]
                with col:
                    col_data = proc_df[feat]
                    min_val = float(col_data.min())
                    max_val = float(col_data.max())
                    mean_val = float(col_data.mean())
                    input_values[feat] = st.number_input(
                        feat, value=round(mean_val, 4),
                        min_value=round(min_val - abs(min_val), 4),
                        max_value=round(max_val + abs(max_val), 4),
                        key=f"pred_{feat}"
                    )

            if st.button("🎯 Predict", type="primary"):
                try:
                    input_df = pd.DataFrame([input_values])
                    prediction = model.predict(input_df)[0]

                    if task_type == "classification":
                        target_enc = prep_info.get("target_encoder")
                        if target_enc:
                            label = target_enc.inverse_transform([int(prediction)])[0]
                        else:
                            label = str(prediction)
                        st.success(f"**Predicted Class: `{label}`**")

                        if hasattr(model, "predict_proba"):
                            proba = model.predict_proba(input_df)[0]
                            classes = model.classes_
                            if target_enc:
                                class_labels = target_enc.inverse_transform(classes)
                            else:
                                class_labels = [str(c) for c in classes]
                            proba_df = pd.DataFrame({
                                "Class": class_labels,
                                "Probability": [round(p, 4) for p in proba]
                            }).sort_values("Probability", ascending=False)
                            st.markdown("**Class Probabilities:**")
                            st.dataframe(proba_df, use_container_width=True)
                    else:
                        st.success(f"**Predicted Value: `{prediction:.4f}`**")
                except Exception as e:
                    st.error(f"Prediction failed: {e}")

        else:
            batch_file = st.file_uploader("Upload CSV for batch prediction", type=["csv"], key="batch_pred")
            if batch_file is not None:
                try:
                    batch_df = pd.read_csv(batch_file)
                    # Keep only known feature columns
                    missing_feats = [f for f in feature_names if f not in batch_df.columns]
                    if missing_feats:
                        st.error(f"Missing columns: {missing_feats}")
                    else:
                        batch_X = batch_df[feature_names].values
                        predictions = model.predict(batch_X)

                        if task_type == "classification":
                            target_enc = prep_info.get("target_encoder")
                            if target_enc:
                                predictions = target_enc.inverse_transform(predictions.astype(int))

                        result_df = batch_df.copy()
                        result_df["Prediction"] = predictions
                        st.markdown("**Batch Predictions:**")
                        st.dataframe(result_df, use_container_width=True)

                        csv_out = result_df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            "⬇️ Download Predictions CSV",
                            data=csv_out,
                            file_name="predictions.csv",
                            mime="text/csv"
                        )
                except Exception as e:
                    st.error(f"Batch prediction failed: {e}")

        st.divider()
        st.markdown("**Export Trained Model**")
        if st.button("💾 Download Model"):
            buf = io.BytesIO()
            joblib.dump(model, buf)
            buf.seek(0)
            st.download_button(
                "⬇️ Download .pkl file",
                data=buf,
                file_name=f"automl_{st.session_state['best_model_name'].replace(' ', '_').lower()}.pkl",
                mime="application/octet-stream"
            )
