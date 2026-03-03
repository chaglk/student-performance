#!/usr/bin/env python3
"""Memory-efficient model training for student performance prediction.

Trains each model sequentially, saves each fitted pipeline to disk,
writes model scores to file, and creates a comparison report.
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
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

RANDOM_STATE = 42
TARGET = "GPA"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train models one-by-one and persist outputs.")
    parser.add_argument("--train-path", default="data/train.csv", help="Path to train CSV")
    parser.add_argument("--val-path", default="data/validation.csv", help="Path to validation CSV")
    parser.add_argument("--test-path", default="data/test.csv", help="Path to test CSV")
    parser.add_argument("--train-sample", type=int, default=300_000, help="Training sample size")
    parser.add_argument("--eval-sample", type=int, default=200_000, help="Validation/test sample size")
    parser.add_argument("--output-dir", default="artifacts", help="Output directory")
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
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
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

    # Release full dataframes early to reduce peak memory.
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

    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            n_estimators=160,
            max_depth=20,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=220,
            max_depth=None,
            min_samples_leaf=1,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    results: list[dict[str, float | str]] = []

    for name, model in models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)

        model_path = model_dir / f"{name}.joblib"
        joblib.dump(pipe, model_path)

        val_pred = pipe.predict(X_val)
        test_pred = pipe.predict(X_test)

        val_rmse, val_mae, val_r2 = evaluate_regression(y_val, val_pred)
        test_rmse, test_mae, test_r2 = evaluate_regression(y_test, test_pred)

        results.append(
            {
                "Model": name,
                "ModelPath": str(model_path),
                "Val_RMSE": val_rmse,
                "Val_MAE": val_mae,
                "Val_R2": val_r2,
                "Test_RMSE": test_rmse,
                "Test_MAE": test_mae,
                "Test_R2": test_r2,
            }
        )

        # Free memory before fitting the next model.
        del pipe, val_pred, test_pred
        gc.collect()

    results_df = pd.DataFrame(results).sort_values("Val_RMSE").reset_index(drop=True)

    scores_csv = out_dir / "model_scores.csv"
    scores_json = out_dir / "model_scores.json"
    comparison_md = out_dir / "model_comparison.md"

    results_df.to_csv(scores_csv, index=False)
    results_df.to_json(scores_json, orient="records", indent=2)

    best = results_df.iloc[0]
    ranking_view = results_df[
        ["Model", "Val_RMSE", "Val_MAE", "Val_R2", "Test_RMSE", "Test_MAE", "Test_R2"]
    ]

    lines = [
        "# Model Comparison",
        "",
        f"Best model by validation RMSE: **{best['Model']}**",
        "",
        "## Ranking (lower Val_RMSE is better)",
        "",
        "```",
        ranking_view.to_string(index=False),
        "```",
        "",
        "## Saved Artifacts",
        "",
    ]

    for _, row in results_df.iterrows():
        lines.append(f"- {row['Model']}: `{row['ModelPath']}`")

    comparison_md.write_text("\n".join(lines), encoding="utf-8")

    print("Saved:")
    print(f"- Models: {model_dir}")
    print(f"- Scores CSV: {scores_csv}")
    print(f"- Scores JSON: {scores_json}")
    print(f"- Comparison report: {comparison_md}")


if __name__ == "__main__":
    main()
