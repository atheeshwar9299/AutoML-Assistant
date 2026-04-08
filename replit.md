# Workspace

## Overview

pnpm workspace monorepo using TypeScript. Each package manages its own dependencies.
Also includes a standalone Python Streamlit application: **AutoML Assistant**.

## Stack

- **Monorepo tool**: pnpm workspaces
- **Node.js version**: 24
- **Package manager**: pnpm
- **TypeScript version**: 5.9
- **API framework**: Express 5
- **Database**: PostgreSQL + Drizzle ORM
- **Validation**: Zod (`zod/v4`), `drizzle-zod`
- **API codegen**: Orval (from OpenAPI spec)
- **Build**: esbuild (CJS bundle)

## AutoML Assistant (Python/Streamlit)

A standalone Streamlit web app for automated machine learning.

- **Location**: `artifacts/automl-assistant/`
- **Entry point**: `artifacts/automl-assistant/app.py`
- **Port**: 5000
- **Python version**: 3.11
- **Workflow**: "AutoML Assistant"
- **Run command**: `cd artifacts/automl-assistant && python3.11 -m streamlit run app.py --server.port 5000 --server.headless true --server.enableCORS false --server.enableXsrfProtection false`

### Key Python Dependencies
- streamlit — web UI
- pandas, numpy — data manipulation
- scikit-learn — ML models and preprocessing
- xgboost, lightgbm — gradient boosting models
- pycaret — AutoML wrapper
- shap — model explainability
- plotly — interactive charts
- matplotlib, seaborn — static charts
- joblib — model serialization

### Features
1. **Data Overview** — upload CSV, view stats, distributions, missing values
2. **Preprocessing** — imputation, encoding, feature engineering (interaction terms, log transforms)
3. **Model Training** — trains 5-7 models with CV, compares performance
4. **Hyperparameter Tuning** — GridSearchCV on best model
5. **Performance Metrics** — accuracy/F1 (classification), R²/RMSE/MAE (regression), confusion matrix, pred vs actual plot
6. **SHAP Explanations** — feature importance and SHAP bar charts
7. **Predictions** — manual input or batch CSV upload + model export (.pkl)

## Key Commands

- `pnpm run typecheck` — full typecheck across all packages
- `pnpm run build` — typecheck + build all packages
- `pnpm --filter @workspace/api-spec run codegen` — regenerate API hooks and Zod schemas from OpenAPI spec
- `pnpm --filter @workspace/db run push` — push DB schema changes (dev only)
- `pnpm --filter @workspace/api-server run dev` — run API server locally

See the `pnpm-workspace` skill for workspace structure, TypeScript setup, and package details.
