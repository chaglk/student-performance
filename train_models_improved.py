#!/usr/bin/env python3
"""Improved and memory-efficient training script for student GPA prediction.

This script trains models sequentially and keeps only models that satisfy:
- Validation and test R2 >= --min-r2
- Saved model size <= --max-model-size-mb
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

try:
    from xgboost import XGBRegressor

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

RANDOM_STATE = 42
TARGET = "GPA"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train improved models and remove weak/oversized ones.")
    parser.add_argument("--train-path", default="data/train.csv", help="Path to train CSV")
    parser.add_argument("--val-path", default="data/validation.csv", help="Path to validation CSV")
    parser.add_argument("--test-path", default="data/test.csv", help="Path to test CSV")
    parser.add_argument("--train-sample", type=int, default=300_000, help="Training sample size")
    parser.add_argument("--eval-sample", type=int, default=200_000, help="Validation/test sample size")
    parser.add_argument("--output-dir", default="artifacts/improved", help="Output directory")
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


def model_candidates() -> dict[str, object]:
    models: dict[str, object] = {
        "RandomForest_Tuned": RandomForestRegressor(
            n_estimators=220,
            max_depth=28,
            min_samples_leaf=1,
            max_features=0.8,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "ExtraTrees_Tuned": ExtraTreesRegressor(
            n_estimators=280,
            max_depth=None,
            min_samples_leaf=1,
            max_features="sqrt",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost_Hist"] = XGBRegressor(
            objective="reg:squarederror",
            n_estimators=260,
            learning_rate=0.06,
            max_depth=7,
            subsample=0.85,
            colsample_bytree=0.8,
            reg_lambda=1.5,
            min_child_weight=2.0,
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )

    return models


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
    models = model_candidates()
    if not models:
        raise RuntimeError("No models available to train.")

    results: list[dict[str, float | str]] = []

    for name, model in models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)

        val_pred = pipe.predict(X_val)
        test_pred = pipe.predict(X_test)
        val_rmse, val_mae, val_r2 = evaluate_regression(y_val, val_pred)
        test_rmse, test_mae, test_r2 = evaluate_regression(y_test, test_pred)

        reasons: list[str] = []
        below_r2 = val_r2 < args.min_r2 or test_r2 < args.min_r2
        if below_r2:
            reasons.append(f"R2<{args.min_r2:.2f}")
        model_path = model_dir / f"{name}.joblib"
        size_mb = 0.0
        kept = False

        # Avoid disk-heavy model serialization when R2 already fails threshold.
        if not below_r2:
            try:
                joblib.dump(pipe, model_path, compress=5)
                size_mb = model_path.stat().st_size / (1024 * 1024)
                if size_mb > args.max_model_size_mb:
                    reasons.append(f"size>{args.max_model_size_mb:.1f}MB")
                    model_path.unlink(missing_ok=True)
                else:
                    kept = True
            except OSError:
                reasons.append("save_failed_no_space_or_size")
                model_path.unlink(missing_ok=True)

        results.append(
            {
                "Model": name,
                "Kept": "Yes" if kept else "No",
                "Delete_Reason": ";".join(reasons) if reasons else "",
                "ModelPath": str(model_path) if kept else "",
                "ModelSizeMB": size_mb,
                "Val_RMSE": val_rmse,
                "Val_MAE": val_mae,
                "Val_R2": val_r2,
                "Test_RMSE": test_rmse,
                "Test_MAE": test_mae,
                "Test_R2": test_r2,
            }
        )

        del pipe, val_pred, test_pred
        gc.collect()

    results_df = pd.DataFrame(results).sort_values("Test_R2", ascending=False).reset_index(drop=True)

    scores_csv = out_dir / "model_scores.csv"
    scores_json = out_dir / "model_scores.json"
    comparison_md = out_dir / "model_comparison.md"
    kept_df = results_df[results_df["Kept"] == "Yes"]

    results_df.to_csv(scores_csv, index=False)
    results_df.to_json(scores_json, orient="records", indent=2)

    lines = [
        "# Improved Model Comparison",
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
                "ModelSizeMB",
                "Val_R2",
                "Test_R2",
                "Val_RMSE",
                "Test_RMSE",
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

    print(results_df.to_string(index=False))
    print("\nSaved:")
    print(f"- Scores CSV: {scores_csv}")
    print(f"- Scores JSON: {scores_json}")
    print(f"- Comparison report: {comparison_md}")
    print(f"- Models folder: {model_dir}")
    print(f"- Models kept: {len(kept_df)} / {len(results_df)}")


if __name__ == "__main__":
    main()
