#!/usr/bin/env python3
"""High-accuracy, memory-aware training with randomized tuning and blending.

Models:
- CatBoost (native categorical handling)
- XGBoost (sparse one-hot pipeline)
- Weighted blend of CatBoost + XGBoost predictions

Retention rule:
- Keep a saved model only if Val_R2 and Test_R2 >= --min-r2
- And model file size <= --max-model-size-mb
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

RANDOM_STATE = 42
TARGET = "GPA"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train tuned CatBoost/XGBoost ensemble with retention rules.")
    parser.add_argument("--train-path", default="data/train.csv")
    parser.add_argument("--val-path", default="data/validation.csv")
    parser.add_argument("--test-path", default="data/test.csv")
    parser.add_argument("--train-sample", type=int, default=800_000)
    parser.add_argument("--eval-sample", type=int, default=250_000)
    parser.add_argument("--cat-trials", type=int, default=18)
    parser.add_argument("--xgb-trials", type=int, default=18)
    parser.add_argument("--min-r2", type=float, default=0.75)
    parser.add_argument("--max-model-size-mb", type=float, default=120.0)
    parser.add_argument("--output-dir", default="artifacts/super_ensemble")
    return parser.parse_args()


def sample_df(df: pd.DataFrame, n: int, seed: int = RANDOM_STATE) -> pd.DataFrame:
    n = min(n, len(df))
    return df.sample(n=n, random_state=seed).copy()


def downcast_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.select_dtypes(include=["float64"]).columns:
        out[c] = out[c].astype("float32")
    for c in out.select_dtypes(include=["int64"]).columns:
        out[c] = pd.to_numeric(out[c], downcast="integer")
    return out


def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    eps = 1e-3
    out["AvgTestScore"] = (
        out["TestScore_Math"] + out["TestScore_Reading"] + out["TestScore_Science"]
    ) / 3.0
    out["StudyAttendance"] = out["StudyHours"] * out["AttendanceRate"]
    out["SupportStudy"] = out["ParentSupport"] * out["StudyHours"]
    out["LeisureLoad"] = out["GoOut"] + out["FreeTime"]
    out["STEMGap"] = out["TestScore_Math"] - out["TestScore_Reading"]
    out["ScienceMathAvg"] = (out["TestScore_Science"] + out["TestScore_Math"]) / 2.0
    out["AttendanceToLeisure"] = out["AttendanceRate"] / (out["LeisureLoad"] + eps)
    out["StudyPerSocial"] = out["StudyHours"] / (out["GoOut"] + 1.0)
    return out


def eval_reg(y_true: pd.Series, y_pred: np.ndarray) -> tuple[float, float, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return rmse, mae, r2


def build_xgb_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)),
                    ]
                ),
                cat_cols,
            ),
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), num_cols),
        ]
    )


def random_catboost_params(rng: np.random.Generator) -> dict[str, Any]:
    return {
        "loss_function": "RMSE",
        "iterations": int(rng.integers(300, 1201)),
        "depth": int(rng.integers(5, 11)),
        "learning_rate": float(np.exp(rng.uniform(np.log(0.015), np.log(0.16)))),
        "l2_leaf_reg": float(rng.uniform(2.0, 18.0)),
        "random_strength": float(np.exp(rng.uniform(np.log(1e-3), np.log(2.0)))),
        "bagging_temperature": float(rng.uniform(0.0, 4.0)),
        "subsample": float(rng.uniform(0.65, 1.0)),
        "random_seed": RANDOM_STATE,
        "verbose": 0,
    }


def random_xgb_params(rng: np.random.Generator) -> dict[str, Any]:
    return {
        "objective": "reg:squarederror",
        "n_estimators": int(rng.integers(250, 1101)),
        "learning_rate": float(np.exp(rng.uniform(np.log(0.015), np.log(0.16)))),
        "max_depth": int(rng.integers(4, 11)),
        "min_child_weight": float(rng.uniform(1.0, 10.0)),
        "subsample": float(rng.uniform(0.65, 1.0)),
        "colsample_bytree": float(rng.uniform(0.65, 1.0)),
        "reg_lambda": float(np.exp(rng.uniform(np.log(1e-3), np.log(20.0)))),
        "reg_alpha": float(np.exp(rng.uniform(np.log(1e-4), np.log(5.0)))),
        "tree_method": "hist",
        "n_jobs": -1,
        "random_state": RANDOM_STATE,
    }


def retention_save(
    artifact: Any,
    name: str,
    model_dir: Path,
    val_r2: float,
    test_r2: float,
    min_r2: float,
    max_size_mb: float,
) -> tuple[str, float, str, str]:
    reasons: list[str] = []
    if val_r2 < min_r2 or test_r2 < min_r2:
        reasons.append(f"R2<{min_r2:.2f}")

    path = model_dir / f"{name}.joblib"
    size_mb = 0.0
    kept = "No"
    if not reasons:
        try:
            joblib.dump(artifact, path, compress=5)
            size_mb = path.stat().st_size / (1024 * 1024)
            if size_mb > max_size_mb:
                reasons.append(f"size>{max_size_mb:.1f}MB")
                path.unlink(missing_ok=True)
            else:
                kept = "Yes"
        except OSError:
            reasons.append("save_failed_no_space_or_size")
            path.unlink(missing_ok=True)
    return (str(path) if kept == "Yes" else "", size_mb, ";".join(reasons), kept)


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(RANDOM_STATE)

    out_dir = Path(args.output_dir)
    model_dir = out_dir / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(args.train_path)
    val_df = pd.read_csv(args.val_path)
    test_df = pd.read_csv(args.test_path)

    train_df = sample_df(train_df, args.train_sample)
    val_df = sample_df(val_df, args.eval_sample)
    test_df = sample_df(test_df, args.eval_sample)

    train_df = downcast_numeric(feature_engineer(train_df))
    val_df = downcast_numeric(feature_engineer(val_df))
    test_df = downcast_numeric(feature_engineer(test_df))

    feat_cols = [c for c in train_df.columns if c != TARGET]
    X_train, y_train = train_df[feat_cols], train_df[TARGET]
    X_val, y_val = val_df[feat_cols], val_df[TARGET]
    X_test, y_test = test_df[feat_cols], test_df[TARGET]
    cat_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()

    del train_df, val_df, test_df
    gc.collect()

    # Tune CatBoost
    best_cat_model = None
    best_cat_params: dict[str, Any] = {}
    best_cat_val_r2 = -np.inf
    best_cat_val_pred = None
    for _ in range(args.cat_trials):
        params = random_catboost_params(rng)
        model = CatBoostRegressor(**params)
        model.fit(X_train, y_train, cat_features=cat_cols)
        val_pred = model.predict(X_val)
        _, _, val_r2 = eval_reg(y_val, val_pred)
        if val_r2 > best_cat_val_r2:
            best_cat_val_r2 = val_r2
            best_cat_params = params
            best_cat_model = model
            best_cat_val_pred = val_pred
        gc.collect()

    # Tune XGBoost
    pre = build_xgb_preprocessor(X_train)
    X_train_t = pre.fit_transform(X_train)
    X_val_t = pre.transform(X_val)
    X_test_t = pre.transform(X_test)

    best_xgb_model = None
    best_xgb_params: dict[str, Any] = {}
    best_xgb_val_r2 = -np.inf
    best_xgb_val_pred = None
    for _ in range(args.xgb_trials):
        params = random_xgb_params(rng)
        model = XGBRegressor(**params)
        model.fit(X_train_t, y_train)
        val_pred = model.predict(X_val_t)
        _, _, val_r2 = eval_reg(y_val, val_pred)
        if val_r2 > best_xgb_val_r2:
            best_xgb_val_r2 = val_r2
            best_xgb_params = params
            best_xgb_model = model
            best_xgb_val_pred = val_pred
        gc.collect()

    results: list[dict[str, Any]] = []

    assert best_cat_model is not None and best_cat_val_pred is not None
    cat_test_pred = best_cat_model.predict(X_test)
    cat_val_rmse, cat_val_mae, cat_val_r2 = eval_reg(y_val, best_cat_val_pred)
    cat_test_rmse, cat_test_mae, cat_test_r2 = eval_reg(y_test, cat_test_pred)
    cat_path, cat_size, cat_reason, cat_kept = retention_save(
        {"model": best_cat_model, "feature_columns": feat_cols, "categorical_columns": cat_cols},
        "CatBoost_RandomSearch",
        model_dir,
        cat_val_r2,
        cat_test_r2,
        args.min_r2,
        args.max_model_size_mb,
    )
    results.append(
        {
            "Model": "CatBoost_RandomSearch",
            "Kept": cat_kept,
            "Delete_Reason": cat_reason,
            "ModelPath": cat_path,
            "ModelSizeMB": cat_size,
            "Val_RMSE": cat_val_rmse,
            "Val_MAE": cat_val_mae,
            "Val_R2": cat_val_r2,
            "Test_RMSE": cat_test_rmse,
            "Test_MAE": cat_test_mae,
            "Test_R2": cat_test_r2,
            "Best_Params": str(best_cat_params),
        }
    )

    assert best_xgb_model is not None and best_xgb_val_pred is not None
    xgb_test_pred = best_xgb_model.predict(X_test_t)
    xgb_val_rmse, xgb_val_mae, xgb_val_r2 = eval_reg(y_val, best_xgb_val_pred)
    xgb_test_rmse, xgb_test_mae, xgb_test_r2 = eval_reg(y_test, xgb_test_pred)
    xgb_path, xgb_size, xgb_reason, xgb_kept = retention_save(
        {"preprocessor": pre, "model": best_xgb_model, "feature_columns": feat_cols},
        "XGBoost_RandomSearch",
        model_dir,
        xgb_val_r2,
        xgb_test_r2,
        args.min_r2,
        args.max_model_size_mb,
    )
    results.append(
        {
            "Model": "XGBoost_RandomSearch",
            "Kept": xgb_kept,
            "Delete_Reason": xgb_reason,
            "ModelPath": xgb_path,
            "ModelSizeMB": xgb_size,
            "Val_RMSE": xgb_val_rmse,
            "Val_MAE": xgb_val_mae,
            "Val_R2": xgb_val_r2,
            "Test_RMSE": xgb_test_rmse,
            "Test_MAE": xgb_test_mae,
            "Test_R2": xgb_test_r2,
            "Best_Params": str(best_xgb_params),
        }
    )

    # Blend weights selected on validation.
    best_w = 1.0
    best_blend_val_r2 = -np.inf
    for w in np.linspace(0.0, 1.0, 21):
        blend_val = w * best_cat_val_pred + (1.0 - w) * best_xgb_val_pred
        _, _, val_r2 = eval_reg(y_val, blend_val)
        if val_r2 > best_blend_val_r2:
            best_blend_val_r2 = val_r2
            best_w = float(w)
    blend_val_pred = best_w * best_cat_val_pred + (1.0 - best_w) * best_xgb_val_pred
    blend_test_pred = best_w * cat_test_pred + (1.0 - best_w) * xgb_test_pred
    blend_val_rmse, blend_val_mae, blend_val_r2 = eval_reg(y_val, blend_val_pred)
    blend_test_rmse, blend_test_mae, blend_test_r2 = eval_reg(y_test, blend_test_pred)
    blend_path, blend_size, blend_reason, blend_kept = retention_save(
        {
            "blend_weight_catboost": best_w,
            "blend_weight_xgboost": 1.0 - best_w,
            "catboost_model": best_cat_model,
            "xgboost_preprocessor": pre,
            "xgboost_model": best_xgb_model,
            "feature_columns": feat_cols,
            "categorical_columns": cat_cols,
        },
        "Blend_CatBoost_XGBoost",
        model_dir,
        blend_val_r2,
        blend_test_r2,
        args.min_r2,
        args.max_model_size_mb,
    )
    results.append(
        {
            "Model": "Blend_CatBoost_XGBoost",
            "Kept": blend_kept,
            "Delete_Reason": blend_reason,
            "ModelPath": blend_path,
            "ModelSizeMB": blend_size,
            "Val_RMSE": blend_val_rmse,
            "Val_MAE": blend_val_mae,
            "Val_R2": blend_val_r2,
            "Test_RMSE": blend_test_rmse,
            "Test_MAE": blend_test_mae,
            "Test_R2": blend_test_r2,
            "Best_Params": f"w_cat={best_w:.2f}; cat={best_cat_params}; xgb={best_xgb_params}",
        }
    )

    results_df = pd.DataFrame(results).sort_values("Test_R2", ascending=False).reset_index(drop=True)
    kept_df = results_df[results_df["Kept"] == "Yes"]

    scores_csv = out_dir / "model_scores.csv"
    scores_json = out_dir / "model_scores.json"
    comparison_md = out_dir / "model_comparison.md"
    results_df.to_csv(scores_csv, index=False)
    results_df.to_json(scores_json, orient="records", indent=2)

    lines = [
        "# Super Ensemble Results",
        "",
        f"Retention rule: keep only if Val_R2/Test_R2 >= {args.min_r2:.2f} and size <= {args.max_model_size_mb:.1f} MB",
        "",
        "```",
        results_df[
            ["Model", "Kept", "Delete_Reason", "ModelSizeMB", "Val_R2", "Test_R2", "Val_RMSE", "Test_RMSE"]
        ].to_string(index=False),
        "```",
        "",
        "## Saved Models",
        "",
    ]
    if kept_df.empty:
        lines.append("No models satisfied retention rules.")
    else:
        for _, row in kept_df.iterrows():
            lines.append(f"- {row['Model']}: `{row['ModelPath']}`")
    comparison_md.write_text("\n".join(lines), encoding="utf-8")

    print(results_df[["Model", "Kept", "Delete_Reason", "Val_R2", "Test_R2", "ModelSizeMB"]].to_string(index=False))
    print("\nSaved:")
    print(f"- {scores_csv}")
    print(f"- {scores_json}")
    print(f"- {comparison_md}")
    print(f"- models kept: {len(kept_df)} / {len(results_df)}")


if __name__ == "__main__":
    main()
