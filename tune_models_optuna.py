#!/usr/bin/env python3
"""Memory-aware model tuning with Optuna for GPA prediction.

Tunes XGBoost and CatBoost, evaluates on validation/test, and keeps only
models that satisfy:
- Val_R2 >= --min-r2
- Test_R2 >= --min-r2
- Model size <= --max-model-size-mb
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

try:
    import optuna
    from optuna.samplers import TPESampler
except ImportError as exc:
    raise SystemExit(
        "Optuna is not installed. Install it with:\n"
        "  pip install optuna\n"
        "Then rerun this script."
    ) from exc

RANDOM_STATE = 42
TARGET = "GPA"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune XGBoost/CatBoost with Optuna and prune weak models.")
    parser.add_argument("--train-path", default="data/train.csv", help="Path to train CSV")
    parser.add_argument("--val-path", default="data/validation.csv", help="Path to validation CSV")
    parser.add_argument("--test-path", default="data/test.csv", help="Path to test CSV")
    parser.add_argument("--train-sample", type=int, default=120_000, help="Training sample size")
    parser.add_argument("--eval-sample", type=int, default=80_000, help="Validation/test sample size")
    parser.add_argument("--output-dir", default="artifacts/optuna_tuned", help="Output directory")
    parser.add_argument("--xgb-trials", type=int, default=25, help="Number of Optuna trials for XGBoost")
    parser.add_argument("--cat-trials", type=int, default=25, help="Number of Optuna trials for CatBoost")
    parser.add_argument(
        "--min-r2",
        type=float,
        default=0.75,
        help="Minimum R2 required on both validation and test to keep a model",
    )
    parser.add_argument(
        "--max-model-size-mb",
        type=float,
        default=120.0,
        help="Maximum allowed model file size (MB)",
    )
    return parser.parse_args()


def sample_df(df: pd.DataFrame, n: int, seed: int = RANDOM_STATE) -> pd.DataFrame:
    n = min(n, len(df))
    return df.sample(n=n, random_state=seed).copy()


def downcast_numeric(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for col in result.select_dtypes(include=["float64"]).columns:
        result[col] = result[col].astype("float32")
    for col in result.select_dtypes(include=["int64"]).columns:
        result[col] = pd.to_numeric(result[col], downcast="integer")
    return result


def evaluate_regression(y_true: pd.Series, y_pred: np.ndarray) -> tuple[float, float, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return rmse, mae, r2


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    categorical_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = [c for c in X_train.columns if c not in categorical_cols]
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=True,
                                dtype=np.float32,
                            ),
                        ),
                    ]
                ),
                categorical_cols,
            ),
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                numeric_cols,
            ),
        ]
    )


def tune_xgboost(
    X_train_t: Any,
    y_train: pd.Series,
    X_val_t: Any,
    y_val: pd.Series,
    n_trials: int,
) -> tuple[dict[str, Any], float]:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "reg:squarederror",
            "n_estimators": trial.suggest_int("n_estimators", 200, 900),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
            "tree_method": "hist",
            "n_jobs": -1,
            "random_state": RANDOM_STATE,
        }
        model = XGBRegressor(**params)
        model.fit(X_train_t, y_train)
        val_pred = model.predict(X_val_t)
        _, _, val_r2 = evaluate_regression(y_val, val_pred)
        return val_r2

    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, float(study.best_value)


def tune_catboost(
    X_train_t: Any,
    y_train: pd.Series,
    X_val_t: Any,
    y_val: pd.Series,
    n_trials: int,
) -> tuple[dict[str, Any], float]:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "loss_function": "RMSE",
            "depth": trial.suggest_int("depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0),
            "iterations": trial.suggest_int("iterations", 250, 900),
            "random_strength": trial.suggest_float("random_strength", 1e-3, 3.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 5.0),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "random_seed": RANDOM_STATE,
            "verbose": 0,
        }
        model = CatBoostRegressor(**params)
        model.fit(X_train_t, y_train)
        val_pred = model.predict(X_val_t)
        _, _, val_r2 = evaluate_regression(y_val, val_pred)
        return val_r2

    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=RANDOM_STATE + 1))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, float(study.best_value)


def maybe_save_model(
    name: str,
    preprocessor: ColumnTransformer,
    model: Any,
    val_r2: float,
    test_r2: float,
    model_dir: Path,
    min_r2: float,
    max_model_size_mb: float,
) -> tuple[str, float, str]:
    reasons: list[str] = []
    if val_r2 < min_r2 or test_r2 < min_r2:
        reasons.append(f"R2<{min_r2:.2f}")

    model_path = model_dir / f"{name}.joblib"
    model_size_mb = 0.0
    kept = False

    if not reasons:
        bundle = {"preprocessor": preprocessor, "model": model}
        try:
            joblib.dump(bundle, model_path, compress=5)
            model_size_mb = model_path.stat().st_size / (1024 * 1024)
            if model_size_mb > max_model_size_mb:
                reasons.append(f"size>{max_model_size_mb:.1f}MB")
                model_path.unlink(missing_ok=True)
            else:
                kept = True
        except OSError:
            reasons.append("save_failed_no_space_or_size")
            model_path.unlink(missing_ok=True)

    return (str(model_path) if kept else "", model_size_mb, ";".join(reasons))


def main() -> None:
    args = parse_args()

    out_dir = Path(args.output_dir)
    model_dir = out_dir / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(args.train_path)
    val_df = pd.read_csv(args.val_path)
    test_df = pd.read_csv(args.test_path)

    train_sample = sample_df(train_df, args.train_sample)
    val_sample = sample_df(val_df, args.eval_sample)
    test_sample = sample_df(test_df, args.eval_sample)

    del train_df, val_df, test_df
    gc.collect()

    train_sample = downcast_numeric(train_sample)
    val_sample = downcast_numeric(val_sample)
    test_sample = downcast_numeric(test_sample)

    feature_cols = [c for c in train_sample.columns if c != TARGET]
    X_train, y_train = train_sample[feature_cols], train_sample[TARGET]
    X_val, y_val = val_sample[feature_cols], val_sample[TARGET]
    X_test, y_test = test_sample[feature_cols], test_sample[TARGET]

    preprocessor = build_preprocessor(X_train)
    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    X_test_t = preprocessor.transform(X_test)

    results: list[dict[str, float | str]] = []

    xgb_best_params, xgb_best_val = tune_xgboost(
        X_train_t, y_train, X_val_t, y_val, n_trials=args.xgb_trials
    )
    xgb_model = XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        n_jobs=-1,
        random_state=RANDOM_STATE,
        **xgb_best_params,
    )
    xgb_model.fit(X_train_t, y_train)
    xgb_val_pred = xgb_model.predict(X_val_t)
    xgb_test_pred = xgb_model.predict(X_test_t)
    xgb_val_rmse, xgb_val_mae, xgb_val_r2 = evaluate_regression(y_val, xgb_val_pred)
    xgb_test_rmse, xgb_test_mae, xgb_test_r2 = evaluate_regression(y_test, xgb_test_pred)
    xgb_path, xgb_size_mb, xgb_delete_reason = maybe_save_model(
        "XGBoost_Optuna",
        preprocessor,
        xgb_model,
        xgb_val_r2,
        xgb_test_r2,
        model_dir,
        min_r2=args.min_r2,
        max_model_size_mb=args.max_model_size_mb,
    )
    results.append(
        {
            "Model": "XGBoost_Optuna",
            "Kept": "Yes" if xgb_path else "No",
            "Delete_Reason": xgb_delete_reason,
            "Best_Val_R2_From_Study": xgb_best_val,
            "ModelPath": xgb_path,
            "ModelSizeMB": xgb_size_mb,
            "Val_RMSE": xgb_val_rmse,
            "Val_MAE": xgb_val_mae,
            "Val_R2": xgb_val_r2,
            "Test_RMSE": xgb_test_rmse,
            "Test_MAE": xgb_test_mae,
            "Test_R2": xgb_test_r2,
            "Best_Params": str(xgb_best_params),
        }
    )
    del xgb_model, xgb_val_pred, xgb_test_pred
    gc.collect()

    cat_best_params, cat_best_val = tune_catboost(
        X_train_t, y_train, X_val_t, y_val, n_trials=args.cat_trials
    )
    cat_model = CatBoostRegressor(
        loss_function="RMSE",
        random_seed=RANDOM_STATE,
        verbose=0,
        **cat_best_params,
    )
    cat_model.fit(X_train_t, y_train)
    cat_val_pred = cat_model.predict(X_val_t)
    cat_test_pred = cat_model.predict(X_test_t)
    cat_val_rmse, cat_val_mae, cat_val_r2 = evaluate_regression(y_val, cat_val_pred)
    cat_test_rmse, cat_test_mae, cat_test_r2 = evaluate_regression(y_test, cat_test_pred)
    cat_path, cat_size_mb, cat_delete_reason = maybe_save_model(
        "CatBoost_Optuna",
        preprocessor,
        cat_model,
        cat_val_r2,
        cat_test_r2,
        model_dir,
        min_r2=args.min_r2,
        max_model_size_mb=args.max_model_size_mb,
    )
    results.append(
        {
            "Model": "CatBoost_Optuna",
            "Kept": "Yes" if cat_path else "No",
            "Delete_Reason": cat_delete_reason,
            "Best_Val_R2_From_Study": cat_best_val,
            "ModelPath": cat_path,
            "ModelSizeMB": cat_size_mb,
            "Val_RMSE": cat_val_rmse,
            "Val_MAE": cat_val_mae,
            "Val_R2": cat_val_r2,
            "Test_RMSE": cat_test_rmse,
            "Test_MAE": cat_test_mae,
            "Test_R2": cat_test_r2,
            "Best_Params": str(cat_best_params),
        }
    )
    del cat_model, cat_val_pred, cat_test_pred
    gc.collect()

    results_df = pd.DataFrame(results).sort_values("Test_R2", ascending=False).reset_index(drop=True)
    kept_df = results_df[results_df["Kept"] == "Yes"]

    scores_csv = out_dir / "model_scores.csv"
    scores_json = out_dir / "model_scores.json"
    comparison_md = out_dir / "model_comparison.md"

    results_df.to_csv(scores_csv, index=False)
    results_df.to_json(scores_json, orient="records", indent=2)

    lines = [
        "# Optuna-Tuned Model Comparison",
        "",
        f"Retention rule: keep model only if Val_R2 and Test_R2 >= {args.min_r2:.2f} and size <= {args.max_model_size_mb:.1f} MB",
        "",
        "## Results",
        "",
        "```",
        results_df[
            [
                "Model",
                "Kept",
                "Delete_Reason",
                "Best_Val_R2_From_Study",
                "ModelSizeMB",
                "Val_R2",
                "Test_R2",
            ]
        ].to_string(index=False),
        "```",
        "",
        "## Saved Models",
        "",
    ]
    if kept_df.empty:
        lines.append("No models satisfied the retention rule.")
    else:
        for _, row in kept_df.iterrows():
            lines.append(f"- {row['Model']}: `{row['ModelPath']}`")

    comparison_md.write_text("\n".join(lines), encoding="utf-8")

    print(results_df[["Model", "Kept", "Delete_Reason", "Val_R2", "Test_R2", "ModelSizeMB"]].to_string(index=False))
    print("\nSaved:")
    print(f"- Scores CSV: {scores_csv}")
    print(f"- Scores JSON: {scores_json}")
    print(f"- Comparison report: {comparison_md}")
    print(f"- Models folder: {model_dir}")
    print(f"- Models kept: {len(kept_df)} / {len(results_df)}")


if __name__ == "__main__":
    main()
